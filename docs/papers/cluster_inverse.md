# Cluster: inverse models, retrieval, benchmarks and spectral pretraining

Reviewed 2026-10-09; updated 2026-11-19 (Wild v2 corrections, 15 new notes; critique of our scorers in
[critique-2026-11.md](critique-2026-11.md)). Scope: spectrum to fingerprint/embedding/structure-score models, candidate retrieval,
the MassSpecGym benchmark and its audit, self-supervised spectral pretraining, the SIRIUS/CSI:FingerID
line, and the CASMI contest reports. Every number below is copied from a per-paper note, which cites the
table or section in the fetched full text under [full/](full/). If a number is not in a note, it is not here.

| Paper | Note | Kind | Full text status |
|---|---|---|---|
| MassSpecGym (NeurIPS 2024 D&B) | [massspecgym.md](massspecgym.md), [leaderboard](massspecgym-leaderboard.md) | Benchmark: retrieval, de novo, simulation | arXiv v3 HTML + supplement from PDF |
| MassSpecGym in the Wild (2026), written by another cluster's agent | [massspecgym-wild.md](massspecgym-wild.md) | Audit of 26 MassSpecGym papers; v1.5; corrected leaderboard | arXiv HTML |
| Spurious evals / Spectraverse decoys (Gupta & Skinnider 2026), written by another cluster's agent | [spurious-evals.md](spurious-evals.md) | Spectrum-blind shortcut; CLM-generated decoys; 17-model re-benchmark | bioRxiv |
| MIST (NMI 2023) | [mist.md](mist.md) | Formula-annotated peak transformer → fingerprint; contrastive fine-tune | bioRxiv JATS + NMI SI (the NMI main text is paywalled) |
| MIST-CF (JCIM 2024) | [mist-cf.md](mist-cf.md) | Formula/adduct ranking | arXiv v1 |
| CSI:FingerID / SIRIUS 4 / COSMIC | [sirius-csifingerid-cosmic.md](sirius-csifingerid-cosmic.md) | Fragmentation tree + kernel fingerprint prediction; confidence score | PNAS PMC; SIRIUS 4 preprint; COSMIC Europe PMC (supplements not fetched) |
| JESTR (Bioinformatics 2025) | [jestr.md](jestr.md) | GCN + binned-spectrum MLP, InfoNCE, same-formula regularizer | arXiv v3 + SI |
| MVP (bioRxiv 2025) | [mvp.md](mvp.md) | Four-view contrastive (graph, fingerprint, spectrum, consensus spectrum) | bioRxiv PDF (SI missing) |
| FLARE (bioRxiv 2026) | [flare.md](flare.md) | Peak-atom late interaction (FILIP-style MaxSim) contrastive | bioRxiv PDF |
| Retrieval loss tradeoff (arXiv 2026) | [retrieval-loss-tradeoff.md](retrieval-loss-tradeoff.md) | Fingerprint vs listwise losses; theory and negatives study | arXiv HTML |
| SpecBridge (arXiv 2026, **withdrawn**) | [specbridge.md](specbridge.md) | DreaMS aligned to frozen ChemBERTa | factual extract only (licence not open) |
| DreaMS (Nat Biotechnol 2025) | [dreams.md](dreams.md) | Self-supervised spectrum transformer pretrained on GeMS (MassIVE) | Nature OA HTML + SI tables |
| GLMR / generative retrieval (AAAI 2026), written by another cluster's agent | [genret.md](genret.md) | Pre-retrieval + generated-molecule re-retrieval | arXiv HTML |
| CASMI 2016 / 2017 / 2022 | [casmi-challenges.md](casmi-challenges.md) | Contest design and winners | J Cheminform 2017 paper; 2017/2022 results web pages |
| MSAlign (NeurIPS 2026) | [msalign.md](msalign.md) | Frozen DreaMS + MolDeBERTa, candidate-set InfoNCE, 7-scorer late fusion | arXiv |
| Separability vs alignability (2026) | [separability-alignability.md](separability-alignability.md) | Audit of frozen alignment; spectrum-blind decoy-prior control; simulated pretraining | arXiv |
| MS-CHER (ICLR 2027 withdrawn) | [ms-cher.md](ms-cher.md) | Retriever + optimal-transport and 2-cleavage fragment-match listwise reranker | OpenReview PDF |
| UncertFP (ICLR 2027 submission) | [uncertfp.md](uncertfp.md) | Evidential per-bit fingerprint fusion of fragment / neutral-loss / peak-difference views | OpenReview PDF |
| CSU-MS2 SI (Anal Chem 2025) | [csu-ms2.md](csu-ms2.md) | CLIP-style retrieval, simulated pretraining, same-formula batches, per-CE models | SI PDF only (main text paywalled) |
| Cross-instrument DG (2026) | [cross-instrument-dg.md](cross-instrument-dg.md) | Contrastive spectrum-ChemBERTa alignment; instrument claim untested | arXiv |
| MS2MetGAN (2026) | [ms2metgan.md](ms2metgan.md) | GAN-generated decoy latents; third-party re-test of 8 tools with isomer decoys | arXiv HTML + SI |
| Bin or not (2025) | [bin-or-not.md](bin-or-not.md) | Binned MLP vs peak-set vs peak-graph (m/z-difference edges), QED regression only | arXiv HTML |
| LSM-MS2 (2025) | [lsm-ms2.md](lsm-ms2.md) | Proprietary spectrum foundation embedding; library search | arXiv |
| Iona (ICLR 2027 submission) | [iona.md](iona.md) | Relative-mass-only spectrum encoder, peptide-scale pretraining, scaling law | OpenReview PDF |
| MS2DeepScore 2.0 (Nat Commun 2026) | [ms2deepscore2.md](ms2deepscore2.md) | Cross-ionisation Tanimoto-predicting Siamese embedding | journal PDF |
| Selective retrieval (2026) | [selective-retrieval.md](selective-retrieval.md) | Confidence signals and risk control for fingerprint retrieval | arXiv |
| Conformal retrieval (2026) | [conformal-retrieval.md](conformal-retrieval.md) | Conformal candidate sets; group-wise calibration on max-p | arXiv + supplement |

Other clusters cover forward models used for retrieval ([cluster_forward.md](cluster_forward.md): ICEBERG,
FraGNNet, GLACIER, MARASON, ESP, ...) and de novo generation (FRIGID, DiffMS, MS-BART, ...).

## Comparison table

Columns: how the model scores a (spectrum, candidate) pair, whether it needs the formula, what negatives it
trains against, its training data, and the best clean retrieval number it has. "Formula track" = MassSpecGym
bonus: ≤256 candidates sharing the true formula, drawn from the 1M, then 4M, then PubChem-118M cascade; MCES split. Under MassSpecGym in the Wild's
§4.3 rule, a model that reads the true formula belongs on the formula track. In the table, "(leaks)" marks a
mass-track number that uses the true formula.

| Method | Score | Formula input | Training negatives | Training data (forbidden?) | MassSpecGym formula track HR@1/5/20 | Mass track HR@1/5/20 |
|---|---|---|---|---|---|---|
| MassSpecGym MIST baseline | Fingerprint cosine | yes (peak subformulae) | none (fingerprint BCE) | MassSpecGym | 9.57 / 22.11 / 41.12 | 14.64 / 34.87 / 59.15 (leaks: run with the true formula, per the loss-tradeoff paper's Table 1 note) |
| MIST + MIST-CF formula (data-safe) | Fingerprint cosine | predicted | – | MassSpecGym | – | 26.64 / 38.47 / 54.90 (Wild Table 2) |
| MIST + true formula | same | true | – | MassSpecGym | – | 51.45 / 66.25 / 80.58 (Wild Table 2; invalid on the mass track) |
| JESTR | Cosine of pooled embeddings | no | in-batch + 32 same-formula PubChem isomers (last 3% of epochs) | MassSpecGym; the paper also trains on NPLIB1/NIST2020 (**NIST**) | 11.85 / 32.95 / 61.46 | 15.13 / 36.75 / 60.32 |
| MVP mol-s / mol-cs | Cosine | yes (peaks annotated with the true formula) | in-batch | MassSpecGym | 11.10 / 31.14 / 61.99; 13.96 / 36.88 / 68.12 (consensus, oracle grouping) | 26.37 / 58.90 / 86.88; 35.99 / 67.97 / 91.92 (leaks) |
| FLARE | Bidirectional peak-atom MaxSim | yes (true formula + adduct) | in-batch only | MassSpecGym | **22.66 / 50.00 / 75.15** (best pure contrastive) | 43.15 / 75.59 / 92.89 (leaks) |
| Loss-tradeoff Emb-Cos (MLP on 0.1-Da bins) | Cosine | no | MassSpecGym candidate set (listwise) | MassSpecGym | 13.62 / 26.33 / 46.50; 14.17 HR@1 when trained on equal-mass negatives | 12.29 / 26.09 / 45.05 |
| MIST vFRIGID (MIST trained on spectra simulated by a train-only ICEBERG) | Fingerprint cosine | yes | – | MassSpecGym + 2.33M simulated spectra of 435k PubChem structures | 53.76 / 65.32 / 74.71 (Wild v1 Table 3; withdrawn as test-informed in v2, clean MIST 4M-aug 40.31) | – |
| ICEBERG forward retrieval | Simulated-spectrum similarity | yes | see [iceberg.md](iceberg.md) | MassSpecGym (Wild staged run: trained on the CE-annotated subset, then CEs imputed for the full test split) | 36.18 / 60.70 / 78.83 (Wild Table 3; missing CEs imputed) | – |
| FRIGID generative retrieval | not described in our notes | yes | – | Decoder pretrained on SAFE-GPT (UniChem includes **HMDB**) | 45.27 / 58.30 / 69.46 (Wild Table 3) | – |
| DreaMS + ChemBERTa (Wild reimplementation) | Cosine to frozen SMILES-LM embedding | no | InfoNCE | GeMS pretraining + MassSpecGym | 6.70 / 19.82 / 40.62 corrected (82.41 inflated) | – |
| SpecBridge (withdrawn) | same family | no | regression, no negatives | DreaMS + MassSpecGym | 84.70 reported; withdrawn. Wild does not name SpecBridge; its own DreaMS + ChemBERTa model (InfoNCE, unlike SpecBridge's regression) drops from 82.41 to 6.70 once corrected | – |
| GLMR (genret) | Frozen ChemFormer pre-retrieval + generated-molecule re-retrieval | – | – | MassSpecGym | 68.48 reported; not independently re-run. The Wild audit's "ChemFormer two-stage" reimplementation of this design drops from 63.89 to 7.60 once canonicalization is fixed. Our matching of that row to GLMR is an inference; the row is unnamed in the text we have | 64.17 reported |
| PubChem default order (no spectrum) | PubChem API order | – | – | – | 49.98 / 54.13 / 61.04 (Wild Table 3) | – |
| Structure-only MPNN (no spectrum) | ground-truth-vs-candidate classifier | – | – | MassSpecGym candidates | 13.8 (spurious-evals Discussion) | 9.5 / 27.7 / 53.5 |
| CSI:FingerID (PNAS 2015) | MKL-SVM fingerprints + Platt-calibrated score | yes | – | 4,138 GNPS + 2,120 Agilent (commercial) compounds; MassBank was the independent test set (**NIST 2017** in SIRIUS 4 / COSMIC training) | not on MassSpecGym; 34.4% top-1 PubChem formula isomers, structure-disjoint CV | – |
| MIST (NMI 2023, own benchmark) | Fingerprint + contrastive | yes | Tanimoto-sampled PubChem isomers | GNPS + MoNA + **NIST20**; augmentation set includes **HMDB** | 37.39 / 72.90 / 88.20 top-1/5/20 vs CSI:FingerID 43.00 / 74.77 / 87.23 (NIST-containing set, Table S4) | – |
| DreaMS fingerprint (NPLIB1) | Fingerprint | no | – | GeMS pretraining; NPLIB1 (contains NIST spectra) | NPLIB1 top-1 32.731 vs MIST contrastive + fingerprint 30.703 (Extended Data Table 1) | – |

Notes on comparability:
- Several reported MassSpecGym retrieval numbers are invalid:
  - SMILES-canonicalization shortcut: Wild's DreaMS + ChemBERTa and ChemFormer two-stage reimplementations.
    SpecBridge (same DreaMS-to-ChemBERTa family) and GLMR (a ChemFormer two-stage design, though with a smaller
    encoder than Wild's: d=256 / 4 layers vs d=512 / 6) are probably affected too. That attribution is our
    inference; Wild does not name them in the text we have.
  - Unreproducible MIST vDiffMS checkpoint (Wild Sec. 6.1.2): MIST vDiffMS 46.42, and DiffMS 32.29 / MIST+MolForge 39.09,
    which reuse it. Separately, Sec. 6.1.1 reports a padding-mask bug in batched MIST inference.
  - Formula leakage into the mass track: FLARE, MVP, and the MIST baseline.

  The audit (massspecgym-wild) found evaluation issues in at least 17 of the 26 papers reporting
  MassSpecGym results. MassSpecGym v1.5 fixes the canonicalization. It does not fix the candidate-prior
  shortcut (PubChem order 49.98% HR@1; structure-only classifier 13.8% on the formula track).
- GLACIER's 69.69 / 48.49 "top-1" (mass/formula; 69.95 / 49.88 with contrastive finetuning) comes from the simulation-challenge **subset**, not the full
  test set (see [cluster_forward.md](cluster_forward.md)). Do not compare it with the rows above.

## November 2026 corrections and update

- **The 53.76 "MIST vFRIGID" row is test-informed and withdrawn** (FRIGID v3; Wild v2). Its augmentation pool
  was chosen with knowledge of test structures. The clean leader on the formula track (Wild v2 Table 3,
  data-safe) is **MIST 4M-aug, 40.31 HR@1**: MIST trained with 78M GLACIER-simulated pairs over 3.9M molecules.
  **GLACIER (forward) gets 39.47** and leads at HR@5/20 (63.50 / 80.46 vs 58.87 / 73.02). Without augmentation
  MIST is 9.57; FLARE 22.66 remains the best pure contrastive entry. Source: the massspecgym-wild note on
  branch lit-denovo (v2 tables). The table below is kept as the October record; read rank 1 as withdrawn.
- **Candidate-set negatives are the largest training-side lever reported.** MSAlign Table 5: in-batch to
  candidate-set negatives, architecture fixed, 19.5 → 47.5 R@1 (MCES mass track); one candidate negative beats
  16k in-batch ones. MS-CHER's listwise fragment reranker adds +8.5 on the formula track (23.47, tie with FLARE).
- **Control for the decoy prior.** Separability-alignability: a spectrum-blind scorer trained on the same
  candidate lists recovers 52-66% of the candidate-training gain. Any candidate-trained scorer needs that control.
- **Isomer decoys are harder than database search for every tool** (MS2MetGAN third-party re-test): CSI:FingerID
  drops from 77.64 to 29.19 top-1 on CASMI2022P when MetaCyc candidates are replaced by ≤10 same-formula PubChem
  isomers.
- **Simulated augmentation needs gap fixes.** Separability's .232 → .463 MRR from 98M GLACIER/FraGNNet spectra
  used squared intensities, a 6.1e-4 floor, mass reweighting and m/z blur.
- **Calibration.** Softmax entropy and max-p are the best correctness signals (selective-retrieval); conformal
  sets are too large for novel structures to filter with (conformal-retrieval).
- No paper reports timsTOF retrieval or a cross-instrument ranking test. De novo baselines (including
  nearest-neighbour fingerprint baselines) are covered by lit-denovo.

## Today's SOTA on MassSpecGym retrieval (as of 2026-10-09)

**There is no live leaderboard.** massspecgym.onrender.com returns "This service has been suspended". The Papers
with Code page redirects to HF trending. The merged record is the GitHub `results/*.csv`, last changed
2025-10-27. Newer entries sit in unmerged model-card PRs on a fork. The best-vetted numbers are the corrected
tables in MassSpecGym in the Wild (arXiv 2606.19624). Details: [massspecgym-leaderboard.md](massspecgym-leaderboard.md).

**Formula (bonus) track: the setting that matches CASMI.**

| Rank | Method (paradigm) | HR@1 / HR@5 / HR@20 | Status |
|---|---|---|---|
| 1 | MIST vFRIGID: fingerprint predictor trained with ICEBERG-simulated spectra (inverse + forward augmentation) | 53.76 / 65.32 / 74.71 | withdrawn 2026-11 (test-informed; see November update) |
| 2 | FRIGID: generative retrieval | 45.27 / 58.30 / 69.46 | audit-valid; HMDB-containing pretraining corpus |
| 3 | ICEBERG: forward-model retrieval | 36.18 / 60.70 / 78.83 | audit-valid |
| 4 | FLARE: pure contrastive, late interaction | 22.66 / 50.00 / 75.15 | audit-valid |
| 5 | MVP consensus | 13.96 / 36.88 / 68.12 | audit-valid; oracle spectrum grouping |
| – | JESTR (merged-CSV leader) | 11.85 / 32.95 / 61.46 | merged |
| ref | PubChem default order, no spectrum | 49.98 / 54.13 / 61.04 | shortcut baseline |

Two observations:
- **At HR@1 a spectrum-blind PubChem ordering (49.98) beats everything except MIST vFRIGID.** At HR@20 it
  (61.04) trails ICEBERG (78.83), FLARE (75.15), MIST vFRIGID (74.71), FRIGID (69.46), MVP (68.12) and
  JESTR (61.46).
- **The best purely inverse retrievers trail forward-augmented inverse models by about 2x at HR@1** (22.66 vs
  53.76). At HR@20, though, FLARE (75.15) and ICEBERG (78.83) match or beat MIST vFRIGID (74.71). That suggests
  a forward-augmented model plus a contrastive or forward score should combine well.

**Mass (standard) track.**
- Clean entries:
  - Merged-CSV leader: JESTR at 15.13 / 36.75 / 60.32.
  - Best data-safe audited entry: MIST with a train-only MIST-CF formula, 26.64 / 38.47 / 54.90.
- Higher self-reported entries (FLARE 43.15, MVP 35.99, the fork-PR MVP card at 36.0 / 68.0 / 91.9)
  annotate peaks with the true formula, according to the papers. The MVP fork-PR card itself declares no
  formula at inference, which contradicts the MVP paper's Methods. By the audit's §4.3 rule they belong on the formula track. Wild Table 2
  shows the size of that effect: random rises from 0.43 to 12.98 HR@1 when candidates are filtered by the true
  formula, and MIST from 26.64 (predicted formula) to 51.45 (true formula).

**Other decoy regimes.** On Spectraverse with CLM-generated decoys (spurious-evals):
- FraGNNet 20.1% and ICEBERG 14.1% top-1 on formula candidates.
- A rank-product ensemble of FraGNNet, ICEBERG, FIORA, MIST and FLARE: 24.0% top-1, 50.8% top-10.
- 13 of 17 models do not beat a modified-cosine nearest-neighbour baseline.
- Only FraGNNet and ICEBERG (both forward models) significantly beat it. Other forward models among the 17,
  such as FIORA, MassFormer, 3DMolMS and GrAFF-MS, did not.

**Older systems (not on MassSpecGym).**
- CSI:FingerID: 34.4% top-1 in PubChem formula isomers (structure-disjoint CV, PNAS 2015).
- SIRIUS 4 on CASMI 2016 positive mode, structure-disjoint: 39.4% top-1.

## CASMI contest record (what won)

- **CASMI 2016**: 208 challenges, ChemSpider candidates (±5 ppm, not formula-restricted).
  - In silico only: CSI:IOKR (86 gold) and CSI:FingerID (70 top-1, best top-1, positive mode only) beat
    MS-FINDER, CFM-ID and MAGMa+.
  - With any information: MS-FINDER plus library search plus database metadata won (146 top-1).
  - Metadata is powerful: ChemSpider reference count alone gave 143 top-1, and MetFrag+CFM+RT+Refs reached
    163 post-contest.
  - Leakage was large: CSI:FingerID fell from 70 to 36 positive-mode top-1 with challenge compounds removed
    from training. On the 87 challenges in nobody's training set, the best top-1 was 16.
- **CASMI 2017**: 243 natural products, QTOF. SIRIUS/CSI:FingerID ("kai") won the in-silico categories.
  Category 4 (PubChem candidates) gave 66/198 top-1, against 33–36 for the IOKR variants and 10 for the best
  non-CSI entry.
- **CASMI 2022**: 500 targets absent from public libraries, raw LC-MS/MS, no candidate lists, one answer per
  target. Priority-set 2D structure: Dührkop 57/222 (26%), Nothias 58/228 (25%), Rutz 58/228 (25%). Dührkop's
  formula accuracy was 94%. MIST-CF later reported 0.868 formula+adduct accuracy on 304 positive-mode spectra,
  equal to the manually curated SIRIUS submission (MIST-CF calls it the winner; the results page declares no
  winner), which covered 272.
- The pattern across contests: fingerprint-prediction retrieval on fragmentation trees (CSI:FingerID and
  CSI:IOKR) won every in-silico category in 2016–2017. CASMI 2022 had no in-silico category and declared no
  winner; SIRIUS-ecosystem teams were near the top. Metadata and priors (reference counts, library hits) matter as much as the
  spectral model. Our ranker's log priors and library/analog features are the analogue, and COSMIC's
  "score gap to runner-up" and "number of candidates" features are cheap additions for a confidence or
  ranker signal.

## What pretraining buys

The evidence is thin, and most of it is not on MassSpecGym retrieval.

- **Self-supervised spectral pretraining (DreaMS).**
  - The paper never fine-tunes from scratch as a control. Its retrieval-like evidence is NPLIB1 fingerprint
    retrieval: DreaMS 32.731 top-1 vs MIST contrastive + fingerprint 30.703 (Extended Data Table 1). DreaMS is
    behind at top-10 (67.719 vs 68.927) and higher k.
  - Its scaling evidence is figure-only, on a zero-shot NIST20 Tanimoto-correlation proxy. Performance rises
    with more high-quality GeMS-A10 spectra but falls when looser or lower-quality spectra are added: "data
    quality appears to be more critical than data scale".
  - The only third-party MassSpecGym number is weak: DreaMS + frozen ChemBERTa gives 6.70 HR@1 once
    corrected. That setup trained only the last 2 DreaMS layers against a frozen text model, so it says
    little about DreaMS as an initializer.
  - SpecBridge (withdrawn) reports last-2-block fine-tuning beating a frozen encoder (36.58 vs 31.33 on its
    Spectraverse setup, Table 7). This is unreliable.
- **Supervised auxiliary pretraining (MIST).** Fingerprint pretraining before contrastive fine-tuning: 28.4%
  vs 24.8% top-1 on NPLIB1 (Table S8). A 5-model ensemble adds about 3 points top-1 (34.45 → 37.39, Table S4, on the NIST20-containing set).
- **Simulated-spectrum augmentation is the largest measured lever.** In Wild Table 1, MIST formula-track
  HR@1 goes from 9.57 with no augmentation to 53.76 when trained on train-split ICEBERG simulations of PubChem
  structures with test molecules excluded. The setting that leaks test molecules reaches 63.85–67.75, so
  leakage control is essential. MIST's own forward augmentation was small by comparison (fingerprint cosine
  0.6880 → 0.6953, NMI Table S5).
- **Structure-only decoder pretraining (FRIGID, generative)** gives clean log-scale gains (next section), but
  it is a generator, not a retriever.

For us, DreaMS weights pretrained on GeMS never saw NIST spectra, but NIST20 was used for their ablation and
selection. AGENTS.md forbids NIST "even for validation", so using them is a user decision; see the Relevance
section of [dreams.md](dreams.md). MassSpecGym v1.5 also ships a "data-safe" DreaMS retrain. The audit does not
detail its training data; if it involves MassSpecGym, the HMDB and NIST issues below apply.

## Data-scaling evidence (learning curves)

| Source | Axis | Evidence | Numbers available as text? |
|---|---|---|---|
| CSI:FingerID (PNAS 2015, Fig. 5 text) | training compounds | About +1 percentage point top-1 per 400 more training compounds, roughly linear between 40% and 90% of the data | yes (stated slope) |
| MIST (NMI Figs. 6c,f, S9) | training fraction 20–100% | Fingerprint cosine and retrieval rise with fraction | figure only |
| DreaMS (Extended Data Fig. 3) | unlabelled pretraining spectra | Rises with more GeMS-A10 data; worse with larger but lower-quality sets | figure only |
| MassSpecGym in the Wild (Table 1) | simulated spectra added | MIST formula-track HR@1 goes from 9.57 to 53.76 with 2.33M simulated spectra (v1; withdrawn as test-informed; clean v2: 40.31 with 78M GLACIER pairs) | yes |
| Retrieval loss tradeoff (Table 5) | number of PubChem hard negatives | Mass HR@1 7.74 (n=64) to 11.64 (n=1024); formula HR@1 11.23 to 14.10; never beats MassSpecGym's own candidates (12.29 / 14.17) | yes |
| FRIGID (Table 13; generative, other cluster) | structure-only pretraining corpus | NPLIB1 top-1 9.22% at 3.2M structures, 16.81% at 25.1M, 20.30% at 112.8M, 25.03% at 1.0B (model size also grows, 82.5M to 247M) | yes |
| Spurious-evals (Supp. Fig. 5) | parameter count | No significant correlation with performance | figure only |

What this says for our 2.18M spectra / 270k molecules:
- Labelled retrieval models in the literature are trained on far less: MassSpecGym train is 194,119 spectra /
  25,046 molecules. The 2.33M-spectrum simulated augmentation behind MIST vFRIGID is our order of magnitude, but
  covers 435k structures.
- So the published curves (CSI's roughly linear gain, MIST's monotone fraction curves) were measured at far
  smaller scale than ours. No paper shows where an inverse retriever saturates at millions of spectra.
- The strongest lever in the literature is more distinct structures via forward simulation, not more spectra
  of the same structures.

## MassSpecGym data and our rules

From [massspecgym.md](massspecgym.md):
- No NIST spectra are distributed, but NIST20/23 was used to filter spectra (Supp. 2.3, datasheet 5.4).
- One input library is `GNPS-NIST14-MATCHES.mgf`, whose labels likely come from NIST14 matches (not described
  in the paper).
- `HMDB.mgf` is an input spectrum library. How many of its spectra survive filtering is unknown.
- HMDB is a stated source of:
  - the structure set in the publication the 1M candidate pool cites (Kretschmer et al.); the exact 1M build
    is unverified;
  - the CANOPUS preprint's training set, which the 4M pool cites; the 4M composition is not documented;
  - the v1.5 2.5M pretraining set, per the HF card.
- NPAtlas and NPASS are not named anywhere.
- `CASMI.mgf` is also an input, so past CASMI spectra may be in the train fold.

AGENTS.md forbids HMDB and NIST "even for features, priors or validation". **Training on or validating against
MassSpecGym therefore needs an explicit user decision.** At minimum we would need to drop HMDB-sourced and
NIST14-match spectra, which the released TSV cannot identify because it has no per-spectrum source column.
`docs/history/external_data_sources.md` §6 ("NIST was not used") is too strong and should be corrected; this
note does not edit it.

## Relevance to CASMI: what to take from this cluster

Our v3_frag:
- spectrum transformer plus fingerprint/graph molecule tower, contrastive retrieval
- fragment-aware cross head trained against 15 same-formula decoys
- trained on 2.18M spectra / 270k molecules, no NIST

1. **We are on the formula track.** v3_frag combines a global embedding score with a local peak-to-graph
   cross head, which is the combination the literature supports.
   - FLARE (local MaxSim) and JESTR (global) rankings correlate weakly: Spearman 0.34, top-10 Jaccard 0.27.
   - Rank-product ensembles add about 4 points.
   - The best pure-contrastive formula-track result is 22.66% HR@1 on MassSpecGym. We have no
     MassSpecGym-protocol number for v3_frag. Getting one needs the data-rule decision above, and the gap is
     unknown.
2. **Forward-simulated augmentation is the biggest documented gain for inverse models** (9.57 → 40.31 HR@1
   for MIST on the clean v2 numbers; the 53.76 row was test-informed). We already have forward v2. Training the inverse tower on forward-v2 simulations of extra
   structures is the analogue of MIST vFRIGID. It needs a test-safe structure set: exclude CASMI-like test
   molecules and their analogs, which the audit's leakage results stress.
3. **Negatives should come from the inference candidate distribution.** In loss-tradeoff Table 5, matched
   negatives beat PubChem Tanimoto hard negatives even at n = 1024. JESTR's same-formula regularizer helped
   on InChIKey splits but not on MassSpecGym's MCES split, consistent with our hard8/mined8 null results.
   Draw the cross head's 15 decoys from our own stage-1 retrieval output.
4. **Merge a query's spectra before scoring.** MVP's consensus spectrum adds about 3 points HR@1 on the
   formula track (13.96 vs 11.10). For CASMI the grouping is legitimate, because each query is one compound.
   Compare this with our mean/max-over-spectra aggregation.
5. **Validation hygiene.**
   - Canonicalize every candidate SMILES, including the truth, with one tool. No feature may depend on SMILES
     string form.
   - Test spectrum-blind baselines on our validation (the PubChem-order and chiral-count shortcuts). Our
     log-prior features could be exploiting the same "common molecule" bias that gives PubChem order 49.98%
     HR@1. That is useful only if CASMI 2026 truths share the bias, so check it on held-out CASMI-like data.
   - Check batched vs single inference for padding-mask bugs, as found in MIST.
6. **Cheap ranker features** suggested by COSMIC and FLARE: the score gap to the runner-up, the candidate
   count, and a parameter-free peak-atom MaxSim from the cross head's states.
7. **Formula/adduct.** MIST-CF-style formula scoring (0.868 formula+adduct accuracy on CASMI 2022) matters
   only where our pools hold several formulas or the adduct is unknown. Our graph scoring requires known
   adducts.

# FlexMS: A Unified Public Benchmark for Molecule Tandem Mass Spectrum Prediction

| | |
|---|---|
| Authors, venue, year | Zhong, Tang, Li, Liu, Yang, Wang, Yang, Xia (HKUST Guangzhou and others); arXiv preprint 2602.22822v4, 24 Jun 2026 (v1 26 Feb 2026 was titled "FlexMS is a flexible framework for benchmarking deep learning-based mass spectrum prediction tools in metabolomics") |
| Links | arXiv https://arxiv.org/abs/2602.22822 (v4 HTML https://arxiv.org/html/2602.22822v4); no code URL appears in v4 |
| Full text | [full/flexms.md](full/flexms.md) |
| Task | benchmark of binned forward prediction (MS/MS simulation), plus candidate retrieval with the predicted spectra |
| Input → output | SMILES / graph + metadata vector (CE, instrument, adduct, ion mode, precursor m/z) → binned spectrum (1-10 Da bins) |

## Claim in one paragraph

FlexMS is a modular benchmark that crosses 11 molecular "embedders" (CNN on one-hot SMILES, GCN, GIN, GAT,
Transformer, ESPF and Daylight fingerprint MLPs, AttentiveFP, an all-descriptor MLP, ChemBERTa, GraphormerV2)
with 3 binned "predictor" heads borrowed from MassFormer, NEIMS and 3DMolMS (MolMS), on public data only
(MassSpecGym, GNPS, MassBank, NPLIB1), with spectra binned at 1, 2, 4, 5 or 10 Da and trained with cosine loss.
Pretrained GraphormerV2 + MassFormer head is best everywhere (MassSpecGym cosine 0.357, Table 2) at about 10-100x the
memory and 150-450x the training time of the others (Table 3). The paper adds difficulty diagnostics (Tanimoto/KS and spectral
entropy shift between splits), data-fraction, learning-rate, pretraining and adduct/instrument transfer ablations,
and a candidate-retrieval test on CASMI 2016 and CASMI 2022. **It does not evaluate any fragment-based model:
ICEBERG, ICEBERG 2.0, GLACIER, FraGNNet, SCARF/MARASON and CFM-ID are absent (zero mentions of ICEBERG in the
text).** So it cannot answer how those rank on public data; its best numbers sit well below published
fragment-model numbers on the nearest comparable protocols (see Results).

## Method

**Framework (Sec. 3.2, App. C.4-C.6, Fig. 1).** Featurizer → Embedder → concat with metadata vector →
Predictor → binned spectrum. Everything is a fixed-length molecule vector h_mol followed by an MLP head; there is
no atom- or fragment-level output.

- Featurizers: Morgan, MACCS, physicochemical descriptors, atom-pair, ErG, Daylight (2048), PubChem (881) bits;
  "all-descriptor" concatenation; one-hot SMILES (58 symbols); ESPF BPE tokens; ChemBERTa embeddings; DGL graphs
  (canonical atom/bond features), AttentiveFP features, optional 3D conformer graphs (UFF).
- Embedders (App. C.8 hyperparameters): CNN 3 conv blocks (32/64/96 channels, kernel 4, out 256); GCN 1 block
  with 3 hidden layers of 64, out 256; GIN 4 layers hidden 64, out 64; GAT 3 blocks hidden 64, out 64;
  Transformer 8 layers, 8 heads, hidden 512, out 128; AttentiveFP 2 layers, out 64; fingerprint MLPs 1024/256/64.
  GraphormerV2 (pretrained, fully finetuned) and ChemBERTa are pretrained; MoleBERT is used for the pretraining
  ablation.
- Metadata encoder (App. C.5): ACE and NCE standardized, with missing-value indicator flags (missing filled with
  -1 after normalisation); instrument type, precursor type and ion mode one-hot (zeroed out if the category count
  differs from a predefined count); precursor m/z binned to integer and treated as discrete; all concatenated
  into h_meta.
- Predictors (App. C.6.2): "MassFormer" head = MLP with bidirectional prediction (forward m/z and reverse
  neutral-loss-from-precursor streams, combined by a learned gate), as in NEIMS/MassFormer; "NEIMS" head =
  smaller MLP with the same bidirectional logic; "MolMS" head = deep residual MLP decoder. Input is
  [h_mol || h_meta].

**Output representation (Sec. 3.1).** Fixed-width m/z bins (1 Da default; 2, 4, 5, 10 Da in ablations). The
task is multi-output regression of per-bin intensity.

**Loss (App. C.8).** "Modified cosine loss defined primarily as (1 - mean(cosine_sim))" over binned spectra.
No contrastive, ranking or candidate term. AdamW, lr 1e-4 default (1e-3 in ablations), weight decay 0, batch
512, up to 100 epochs, early stopping on validation cosine. Single seed (42) for data.

**Retrieval (App. C.2).** For each query, predict a spectrum for every candidate under the query's metadata
and rank by cosine with the observed (binned) query spectrum (Eqs. 16-17). No learned scorer.

**Answers to the six questions.**
- (a) Fragment support: none. Pure binned output; no enumeration, no learned fragments, no formula annotation.
  Appendix E lists "peak-list prediction, formula-aware decoding" as future work.
- (b) Intensity: per-bin regression from an MLP (bidirectional forward/reverse gate for the MassFormer and NEIMS
  heads), loss 1 - cosine on binned spectra. Intensity transform (sqrt or not) is not stated.
- (c) Multi-CE: CE enters only as a standardized scalar (ACE and NCE with missingness flags) in the metadata
  vector; one spectrum is predicted per condition. For CASMI 2016 retrieval the NCE 20/35/50 spectra are
  "combined into a single query representation" (how candidates are predicted against a merged query is not
  stated). CE shift is listed as unexplored in App. E.
- (d) Instrument: one-hot instrument type in the metadata vector. Orbitrap vs QTOF transfer is an ablation
  (Table 7, S5).
- (e) Discriminative / contrastive training against candidates: none.
- (f) MassSpecGym simulation is reported only as cosine / JS at 1 Da bins (not the official 0.01 Da bins, and
  no MSG retrieval HR@k). No NIST. Retrieval is on CASMI 2016/2022 only. It does not compare with ICEBERG 2.0 or
  GLACIER and, on the nearest protocols, is far below them and below the original NIST-trained MassFormer
  (Results).

## Data

- MassSpecGym: 231k spectra, 29k molecules, official MCES-based split (App. C.1).
- GNPS: >322k spectra, >16k molecules; random and Bemis-Murcko scaffold 80/10/10 splits built by the authors.
- MassBank: >62k spectra, >4k molecules; random and scaffold 80/10/10.
- NPLIB1 (CANOPUS/MIST natural-product set): about 8k spectra, 7k molecules; three predefined splits.
- CASMI 2016 (Orbitrap, [M+H]+, 124 compounds stated; see caveat on 198) and CASMI 2022 (Orbitrap, [M+H]+ and
  [M+Na]+, 228 compounds) for retrieval only.
- No NIST, no proprietary library (stated design goal: public data only). NPLIB1 is GNPS-derived. All are
  allowed for us; nothing to flag.
- Which training set backs the CASMI retrieval models is not stated (presumably one of the above; GNPS/MassBank
  contain many CASMI 2016 compounds, and no InChIKey filtering against CASMI queries is described).

## Results

**Table 2 (MassSpecGym official split, resolution not printed in the caption; matches the 1 Da curves in
Fig. S7):** cosine, best per predictor in bold.

| Pred | CNN | GCN | GIN | GAT | Trans | ESPF | DL | Attn | AllDes | CBTa | GFv2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MassFormer | .316 | .306 | .329 | .317 | .310 | .310 | .324 | .323 | .332 | .317 | **.357** |
| NEIMS | .303 | .302 | .324 | .304 | .305 | .297 | .308 | .314 | .319 | .303 | **.354** |
| MolMS | .226 | .240 | .247 | .240 | .224 | .212 | .229 | .248 | .241 | .233 | **.271** |

JS similarity, same table: MassFormer head .471-.516 (GFv2 best), NEIMS .454-.488, MolMS .430-.457.
Every non-pretrained embedder falls within about 0.03 cosine of every other with the same head; the head matters
more than the embedder except for GFv2.

**Table 3 (cost per training forward pass, batch 512):** GFv2 123.5 s and 24.4 GB with the MassFormer head vs
0.27-0.82 s and 0.1-2.9 GB for the others; ChemBERTa 3.5 s.

**Table 4 / S2 (MassSpecGym training fraction, MassFormer head, cosine):** at 25% of scaffolds, CNN .254 and
ESPF .251 lead and GFv2 is .241, GCN .185; at 100% GFv2 .357. The pretrained advantage only appears with data.

**Table 6 (MoleBERT pretrained vs random init, 1 Da, cosine):** MassFormer head MB-random .536/.520,
MB-scaffold .412/.384, MSG .341/.314, NPLIB1 .594/.534. Pretraining gives +0.02-0.06, larger on scaffold and
NPLIB1 splits.

**Table 7 (cross-domain, cosine):** Orbitrap→QTOF transfers better than QTOF→Orbitrap (MassFormer+GFv2 .345 vs
.285); [M+Na]+→[M+H]+ transfers better than the reverse for most embedders (MassFormer+GIN .273 vs .203) despite
Na being 15% of MSG. Table S5 within-domain: QTOF test cosine > Orbitrap (GFv2 .388 vs .339), [M+H]+ > [M+Na]+
(.380 vs .260).

**Table 1 / S1 (split diagnostics):** mean cross-set Tanimoto is about 0.08-0.11 for every split, random or
scaffold; KS statistics separate scaffold from random (GNPS-S train-test log p -45.7, MB-S -274, MSG -61.9; GNPS-R
-0.08). Spectral entropy: GNPS/MB/MSG about 1.6-1.7 nats, NPLIB1 about 2.85.

**Table 8 (CASMI 2016 retrieval, 1 Da; ChemSpider mass-window candidates, about 1,251 per query):**

| Embedder | MF R@1 | MF R@10 | MF NormR | NEIMS R@1 | NEIMS R@10 | NEIMS NormR | MolMS R@1 | MolMS R@10 | MolMS NormR |
|---|---|---|---|---|---|---|---|---|---|
| GCN | .167 | .546 | .147 | .081 | .535 | .131 | .147 | .530 | .197 |
| AllDes | .197 | .581 | .170 | .207 | .551 | .132 | .136 | .439 | .185 |
| Attn | .131 | .611 | .129 | .081 | .525 | .127 | .126 | .591 | .157 |
| GFv2 | .152 | .667 | .102 | .207 | .641 | .113 | .172 | .606 | .157 |

(CNN, Trans, ESPF, ChemBERTa are near random: R@1 .005-.035, NormR .31-.43.)

**Table S4 (CASMI 2022, PubChem 10 ppm, capped at 10,000, mean 4,849 candidates):** best R@1 .028 (GFv2+NEIMS),
best R@10 .188 (GFv2+MassFormer), best NormR .176. The DL and AllDes rows are identical to four decimals in every
column (likely a copy error).

**Figures.** Fig. S1: normalized-rank distribution is heavy-tailed; for GFv2 + MassFormer head about 10-15% of queries have NormR > 0.4,
i.e. the forward score is close to uninformative or anti-informative for them. Fig. S7: cosine/JS rise
monotonically from 1 to 10 Da bins for every model (an output-dimension effect, as the authors say). Fig. S8
(CASMI 2016 retrieval vs bin width): top-1 and top-10 are flat or fall with coarser bins for most embedders and
NormR is flat or rises; this contradicts the App. D.9 text that "coarser resolutions universally yield improved
retrieval accuracy". Fig. S5: GFv2 at lr 1e-3 collapses in CASMI 2016 top-10 (about 0.06) while its
reconstruction cosine looks fine.

**Comparison with fragment models and the original MassFormer (protocols differ; read as orders of magnitude).**
- Same CASMI 2016 [M+H]+ ChemSpider protocol: original MassFormer (trained on NIST+MoNA) gets Top-1 .29 and
  normalized rank .036 ([massformer.md](massformer.md), Table 1-2). FlexMS's best public-data model gets R@1
  .207 and NormR .102. Public-only training at 1 Da costs roughly a third of top-1 and triples the normalized rank
  here; training-set and query-set differences (see caveats) also contribute.
- MassSpecGym simulation: FraGNNet 0.52 cosine at 0.01 Da bins ([massspecgym.md](massspecgym.md), Table 4)
  vs FlexMS best 0.357 at 1 Da bins, which is the easier binning. ICEBERG 2.0 / GLACIER report MSG retrieval
  top-1 (64-70% mass, 44-50% formula; [glacier.md](glacier.md) Table 1), which FlexMS does not measure.
- Conclusion on the key question: the paper provides no ranking of ICEBERG/GLACIER/FraGNNet on public data. Its
  own evidence is consistent with binned fixed-vector predictors being far behind fragment-resolved ones.

## Limitations and caveats

- Authors: does not cover the latest SOTA methods or training tricks (Sec. 5); binned-only (App. E); CE and
  other condition shifts unexplored.
- Scope: every model is a molecule-vector to binned-spectrum MLP. Conclusions such as "GFv2 + MassFormer head is
  best" are conditional on that family and say nothing about fragment-level models.
- CASMI 2016 query count: the text says 124 compounds, Table S3 says "312/208 cases", and the Table 8 values are
  all multiples of 1/198 (0.0051 = 1/198, 0.2071 = 41/198, 0.6667 = 132/198). The evaluated set is probably 198
  queries, so the protocol differs from MassFormer's 124 despite the stated alignment.
- No leakage control is described between GNPS/MassBank training spectra and CASMI 2016/2022 queries.
- Mean cross-set Tanimoto (about 0.1 everywhere) is an uninformative leakage statistic; nearest-neighbour
  similarity would be the relevant one. The KS tests with n in the millions make any shift "significant".
- Single seed, no error bars on any table; best-of rankings among values 0.005 apart are noise.
- Some conclusions in the prose are not supported by the figures (D.9 resolution claim vs Fig. S8) and some
  mechanistic explanations (GCN "low-pass filter" helps retrieval; Na→H "forces deeper representations") are
  untested stories.
- Which dataset trains the retrieval models, and how merged multi-CE queries are scored, is not stated.

## Relevance to CASMI

- **Forward model choice.** Nothing here argues for binned fixed-vector forward models; our fragment-enumerating
  F is already in a stronger family. The paper's numbers (public-only, 1 Da) suggest binned MLP predictors would
  be a weak baseline for us, and its CASMI 2016 normalized rank of about 0.10 is far from useful at MRR@25.
- **Retrieval vs reconstruction mismatch.** GCN ranks candidates better than its cosine predicts; GFv2 at lr 1e-3
  keeps cosine but collapses in retrieval; fingerprint MLP (AllDes) is near GFv2 on R@1. This repeats the
  MassFormer/ESP observation that spectrum fidelity and candidate discrimination are different objectives.
  Bears on our fact that F (trained on positives only, likelihood) is not trained against the rivals it meets:
  model selection for F should use a rival-ranking metric, not likelihood or cosine. (Inference from their
  evidence; their setting is mass-window candidates, much easier than our same-formula near-isomers.)
- **Instrument/adduct transfer.** Orbitrap→QTOF transfers better than the reverse and QTOF test spectra are
  easier (Table 7, S5). Weak support for training on the Orbitrap-heavy public pool and evaluating on QTOF-like
  (timsTOF) data without a large penalty; the effect sizes are small and single-seed. [M+Na]+ is much harder
  (cosine .26 vs .38), relevant only if hidden queries include Na adducts.
- **Pretraining.** Pretrained molecule encoders add +0.02-0.06 cosine, more on scaffold/NP splits, and need data
  and a low lr. For a fragment model the analogue would be pretrained atom embeddings; the evidence is weak.
- **Benchmark construction.** Their CASMI 2022 PubChem 10 ppm pool (mean 4,849) is a different difficulty regime
  from same-formula windows; normalized rank is not comparable to MRR@25. Nothing to adopt beyond reporting
  per-query rank distributions (Fig. S1) to expose the anti-informative tail, which we should also track for F.
- Not useful: no new architecture, loss or candidate-aware training; no NP-specific findings beyond NPLIB1's
  higher entropy (2.85 nats vs about 1.7), which matches natural products fragmenting into more peaks.

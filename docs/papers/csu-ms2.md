# CSU-MS2: A Contrastive Learning Framework for Cross-Modal Compound Identification from MS/MS Spectra to Molecular Structures

| | |
|---|---|
| Authors, venue, year | Ting Xie, Hailiang Zhang, Qiong Yang, Jinyu Sun, Yue Wang, Jia Long, Zhimin Zhang, Hongmei Lu (Central South University, Changsha); Analytical Chemistry 97(25):13350-13360, published 20 Jun 2025, DOI 10.1021/acs.analchem.5c01594 |
| Links | Paper (paywalled, "Available to Purchase"): https://doi.org/10.1021/acs.analchem.5c01594; Supporting Information (free, 38 pp): ac5c01594_si_001; code + checkpoints: https://github.com/tingxiecsu/CSU-MS2; web server: https://huggingface.co/spaces/Tingxie/CSU-MS2; structure DB: https://huggingface.co/datasets/Tingxie/CSU-MS2-DB; pretraining data (CC BY): https://zenodo.org/records/17756840 |
| Full text | [full/csu-ms2.md](full/csu-ms2.md): factual extract of abstract + SI + code. **Main article text not obtained** (paywalled; no preprint found on arXiv / bioRxiv / ChemRxiv / Research Square; Unpaywall's "OA" pointer is the Zenodo data record, not the paper) |
| Task | inverse retrieval (CLIP-style spectrum and molecular-graph dual encoder) |
| Input → output | MS/MS peak list (+ precursor mass for candidate filtering, + collision energy for model weighting) → cosine scores over candidates within 10 ppm of the [M+H]+ neutral mass |

Scope warning: the architecture, losses, training recipe and ablations below come from the SI and the
released code. The main-text tables (per-method comparison, the three external test sets, CASMI 2022) are
known only through the abstract's headline numbers and an independent re-evaluation by MS2MetGAN (arXiv
2603.13342). Treat anything about the main text as second-hand.

## Claim in one paragraph

CSU-MS2 is a CLIP-style dual encoder with three training stages:
1. Pretraining on about 3M CFM-ID 4.0-predicted spectrum–structure pairs per collision-energy level.
2. "Isomer-specific" pretraining on about 452k ICEBERG-predicted spectra, batched so that same-formula
   isomers share a batch.
3. Fine-tuning on experimental NIST23 (hr_msms_nist) plus MassSpecGym spectra.

The two encoders are a peak transformer over spectra and a GIN over molecular graphs. Each is pooled by
an "External Space Attention" (ESA) module, i.e. channel-wise softmax attention pooling. A separate model
is trained for each of three collision-energy bands, and their scores are blended at inference by the
query's collision energy.

Headline (abstract): Recall@1 75.45% for 1,047 test spectra searched against a 1,001,047-compound library
(1M random PubChem compounds plus the test compounds). That beats CFM-ID 68.38, SIRIUS 64.85, MetFrag
48.59 and CMSSP 30.47. Blood-metabolite search reaches Recall@10 91.67%. An independent benchmark puts it
much lower:
- MS2MetGAN, MetaCyc database search: mean top-1 38.19% over 9 public sets.
- MS2MetGAN, isomer-decoy search: mean top-1 22.38%, last among 9 tools.

## Method

**Spectrum encoder** (SI Fig. S6a; code `MSModel`):
- **Peak embedding.** Each peak is [Fourier(m/z) || intensity scalar], passed through a linear layer
  ("input_compress") to d = 256.
- **Fourier features.** The MIST-style `FourierEmbedder` uses fixed sinusoidal frequencies spanning
  wavelengths 10^-2.5 to 10^3.3 Da over 256 dimensions. It encodes absolute m/z with sub-mDa resolution
  and has no learned parameters.
- **Transformer.** 3 layers of MIST's `TransformerEncoderLayer` (nhead 8, FFN 4d, dropout 0.1), with no
  pairwise features and no additive attention. Padding masks are applied through `src_key_padding_mask`.
- **Preprocessing** (code `spectrum_processing`):
  - matchms `normalize_intensities` (linear, base peak = 1), then `select_by_mz(0, 1500)`.
  - m/z is rounded to 4 decimals.
  - No intensity transform (no sqrt or log) and no peak cap: every peak below m/z 1500 is read.
  - No precursor token, no formula annotation, no neutral-loss tokens. Neutral losses can only be learned
    through attention between peaks; the SI shows attention maps on peak pairs 18.0105 apart.
- **Augmentation**, applied only to CFM-ID spectra and on the fly (SI Text S1):
  1. Of the peaks below 0.001 relative intensity, 20% are deleted at random.
  2. Every peak's intensity is scaled by a uniform factor in [-30%, +30%].
  3. Zero to ten noise peaks are added at random m/z, each with intensity in [0, 0.01].

**Molecule encoder** (code `SmilesModel`; SI Table S2):
- A 5-layer GINE with emb_dim 300, BatchNorm, and dropout 0.3, following MolCLR. The config points
  `smilesmodel_finetune_path` to a "pretrained_gin" checkpoint, so the GIN is probably MolCLR-style
  pretrained. The SI does not state this.
- Atom features: element, chirality tag, hybridisation, valence, degree.
- Bond features: bond type and bond direction.
- Chirality and bond direction are inputs, so stereoisomers can in principle get different embeddings.
- SI Fig. S8 compares GCN, GAT, GIN, GraphSAGE and DGCNN on validation: GIN is best (R@1 about 37 vs
  35-37). The differences are small.

**ESA pooling** (SI Fig. S6b; code `ESA_SPEC` / `ESA_SMILES`). For token features F (S x D):

    Q = Linear(LayerNorm(F))      (S x C)
    A = Linear1(Q)                (S x C)
    w = softmax over tokens of A, computed separately for each channel; padded tokens masked
    z = sum over tokens of w * Q  (C)

That is a per-channel attention pool with a learned linear "external memory". Then come a linear
projection (embed_dim 256) and L2 normalisation inside the loss.

**Loss** (SI Text S2, Fig. S5; code `NTXentLoss`). Symmetric CLIP InfoNCE over the batch:

    l_i(m->s) = -log [ exp(cos(m_i, s_i)/tau) / sum_k exp(cos(m_i, s_k)/tau) ]
    l_i(s->m) analogous
    L = (1/N) sum_i [ lambda * l_i(m->s) + (1 - lambda) * l_i(s->m) ]

- lambda = 0.75 (config `alpha_weight`).
- tau is learnable, initialised at 0.1, with the logit scale clipped at 100.
- Labels are one-hot on the diagonal, and duplicate molecules within a batch are not masked (code).
  Spectra of the same compound in one batch are therefore treated as negatives: false negatives in
  fine-tuning, where compounds have several spectra.

**Negatives by stage:**
- **Stage 1, CFM-ID pretraining:** in-batch random negatives. Batch 3,000, AdamW, wd 1e-4, 10 warm-up
  epochs at 5e-5, then cosine decay, 200 epochs, 144 h per CE model on 3x RTX 6000 Ada.
- **Stage 2, isomer pretraining:** "isomers with the same molecular formula were grouped into the same
  batch". Batch 1,000, lr 1e-6, 300 epochs. Negatives are therefore mostly same-formula isomers, the only
  formula-matched negatives in the recipe.
  - Fig. S2b shows the isomer groups are small sets (e.g. pentose isomers) with ICEBERG-simulated
    spectra.
  - How the structures were chosen (which DB, how many per formula, whether ring/positional isomers
    dominate) is in the main text, which we do not have.
- **Stage 3, fine-tuning:** in-batch random negatives. Batch 3,000, lr 1e-5, 3,000 epochs, 24 h per CE
  model.

**Collision-energy handling.**
- Separate models are trained per CE band.
  - From NIST23 (Fig. S1): low 5-15, median 15-25, high 35-50 (units as reported by NIST, so eV or NCE
    by instrument).
  - Released checkpoints come in `hcd_model/{low,median,high}_energy` and `qtof_model/...`, i.e.
    separate HCD (Orbitrap) and QTOF families.
- At inference (`search_user_defined_library.py`), the query is encoded by all three models. Scores are
  blended with inverse-distance weights w_k proportional to 1 / |CE - c_k|, with c = 10, 20, 40.
  - A CE of exactly 10, 20 or 40 divides by zero. The code has no guard.
  - Each spectrum is one input. There is no merging of a multi-CE set beyond this per-spectrum
    weighting.
- Instrument conditioning is by model choice (HCD versus QTOF family). Adduct: candidate search assumes
  [M+H]+ (neutral mass = precursor - 1.008). The training mix includes many adducts (Fig. S1a), but
  adduct is not an input.

**Candidate retrieval at serving.**
- Structures within 10 ppm of the neutral mass, so a mass window, not formula filtering.
- The precomputed structure database "SSFDB / CSU-MS2-DB" holds 23 sources (Table S3): BloodExp, ChEBI,
  ChemFOnt, ContaminantDB, DrugBank, ECMDB, Exposome-Explorer, FooDB, HMDB, KEGG, KNApSAcK, MCDB, MiMeDB,
  NANPDB, NPAtlas, Phenol-Explorer, PMhub, PMN, SMPDB, STOFF-IDENT, T3DB, TCMSP and YMDB.
- External test set 3 used MIST-CF formula filtering (Fig. S21a).

## Data

| Stage | Source | Size (per CE level, train/val/test) | Forbidden for us? |
|---|---|---|---|
| Pretraining | CFM-ID 4.0 (`params_se_cfm`) predictions of structures from an unnamed "structural database" (Fig. S2a) | ~2.97M per level (2.38M / 0.59M) (Table S1) | CFM-ID 4.0 is trained on **METLIN** (closed, commercial). Simulated data from a model trained on a closed library: the rule is on libraries; treat as **at least questionable**. The released pretraining set is on Zenodo (CC BY) |
| Isomer pretraining | ICEBERG predictions for same-formula isomer groups (Fig. S2b) | ~452k per level (362k / 90k) | The ICEBERG checkpoint is not named in the SI. Public ICEBERG checkpoints are trained on **NIST20** or NPLIB1 (NIST-derived), so **likely NIST-derived** |
| Fine-tuning | Experimental **NIST23 hr_msms_nist** + MassSpecGym, matchms-cleaned (Fig. S2c) | 26,136 / 37,586 / 37,992 (low/median/high), split 79/20/1 (e.g. low: 20,698 / 5,175 / 263) | **NIST23: forbidden.** MassSpecGym: allowed |
| CID test | 400 QTOF CID spectra from MassSpecGym, deduplicated against CSU-MS2 and CMSSP training sets | 400 queries vs 1,000,400 compounds | allowed |
| External tests (main text) | MTBLS265 (human), PMhub (plant), CASMI 2022, MTBLS2956 (sweet potato, 19 spectra) | not in SI except MTBLS2956 | allowed |

The NIST23 subset is about 80% Orbitrap, about 15% IT-FT and a sliver of QTOF (Fig. S1a pie). [M+H]+
dominates (about 230k), then [M-H]- (about 70k), with a long tail of in-source-loss and multimer adducts.
The NIST share of the fine-tuning set is not given in the SI.

**Split.** The fine-tuning test set is a 1% random hold-out (Fig. S2c), totalling 1,047 = 263 + 378 + 406,
which matches the abstract's 1,047 spectra.
- From the SI we cannot tell whether the split is by spectrum, InChIKey or scaffold.
- Fig. S2c is drawn at the spectrum level, and nothing mentions structure disjointness for the main test.
  The CID test set is explicitly deduplicated, which suggests the main test set may not be. Unverified.
- The headline library is 1M random PubChem compounds plus the test compounds. Within 10 ppm, most
  decoys are random PubChem molecules of matching mass, not curated near-isomers.

## Results

**From the abstract (main-text numbers; tables not seen).** Recall@1 on 1,047 test spectra against
1,001,047 compounds: CSU-MS2 75.45, CFM-ID 68.38, SIRIUS 64.85, MetFrag 48.59, CMSSP 30.47. Blood-metabolite
domain search: Recall@10 91.67%.

**From the SI (figures read off plots where marked):**
- **Augmentation ablation** (Text S4, Fig. S9; 3M pretraining):
  - All three augmentations: R@1 74.45, R@3 88.06, R@5 91.02.
  - No augmentation: about 70.4 / 85.9 / 89.0 (plot).
  - Each single augmentation lands in between (about 71.5-72.5 R@1).
  - On the 300k pretraining set the augmentation effect was "modest".
- **Isomer-specific pretraining** (Fig. S10, plot): R@1 about 69 without vs about 75 with. Top-10 about 89
  vs about 96; top-100 about 96.5 vs about 99.7. This is the largest single ablation gain in the SI.
- **Low-intensity peaks** (Text S7, Fig. S16, plot): retraining with peaks below 5% of base removed drops
  R@1 from about 75.5 to about 64.5, R@3 from about 88 to about 78, and R@5 from about 91 to about 81.
  - This is a direct measurement that peaks under 5% carry about 11 R@1 points of identification signal
    for this architecture.
- **CID test** (Text S6, Fig. S12): CSU-MS2 R@1 63.50 vs CMSSP 49.75. Against 1,000,400 compounds,
  CSU-MS2 reaches about 99% at top-100 vs about 80% for CMSSP (plot).
- **Structure-encoder choice** (Fig. S8, validation, early configuration): R@1 GCN about 35.5, GAT about
  36.8, GIN about 37.2, GraphSAGE about 34.8, DGCNN about 36.5.
- **MTBLS2956 sweet potato** (Text S9): 9/19 correct at rank 1 against PMhub (10/19 present in the DB).
  After adding the missing 9 compounds: 15/19.
- **External test set 3** (Fig. S21): 177 queries after MIST-CF formula filtering. About 78 have top-1
  Tanimoto (RDKit FP) of 1.0 to the truth, i.e. about 44% exact. Wrong top-1s spread broadly over
  Tanimoto 0.1-0.8.

**Independent re-evaluation (MS2MetGAN, arXiv 2603.13342, Tables 1-2 and S8/S17).** Precursor-mass
search on public benchmarks:
- MetaCyc database search, top-1 % (Table 1):

  | Set | CSU-MS2 | CMSSP | CSI:FingerID | CFM-ID |
  |---|---|---|---|---|
  | CASMI2016SP | 26.23 | 88.52 | 59.84 | 69.67 |
  | CASMI2017SP | 54.76 | 92.86 | 64.29 | 61.90 |
  | CASMI2016FP | 24.41 | 85.04 | 86.88 | 66.40 |
  | CASMI2017FP | 30.14 | 75.34 | 30.82 | 42.47 |
  | CASMI2022P | 41.61 | 44.72 | 77.64 | 65.84 |
  | GNPS-S | 43.01 | 18.65 | 34.72 | 8.29 |
  | GNPS-M | 44.33 | 85.57 | 22.68 | 29.90 |
  | EMBL-MCF | 22.19 | 11.25 | 50.16 | 8.36 |
  | MoNA | 57.02 | 6.73 | 19.88 | 6.73 |
  | Mean | 38.19 | 56.52 | 49.66 | 39.95 |

- Isomer decoys (Table 2): CSU-MS2 top-1 7.38 / 16.67 / 7.61 / 20.55 / 11.80 / 29.02 / 28.87 / 22.19 /
  57.31, mean 22.38. That is the lowest mean of the nine tools (MIDAS 45.23, SF-Matching 68.72, MAGMa+
  26.27, CSI:FingerID 45.78, CFM-ID 52.02, MetFrag 37.14, CMSSP 53.31, MS2MetGAN 79.35).
- **Caveats:**
  - The MS2MetGAN authors remove overlap only with their own training data, not with CSU-MS2's.
  - They run the released checkpoints with default parameters.
  - The decoy and MetaCyc settings differ from CSU-MS2's own.
- **Why it matters:** this is the closest thing to a same-formula-isomer stress test of CSU-MS2, and it
  ranks the truth first about 8-20% of the time on the CASMI sets.

**Protocol comparability.**
- No MassSpecGym benchmark numbers (formula or mass track, MCES split) are reported in what we can see.
- MassSpecGym spectra are part of the fine-tuning data, so a MassSpecGym test would also need a split
  audit.
- No comparison with MIST, JESTR, MVP or FLARE in the SI.
- The MassSpecGym in the Wild audit does not cover CSU-MS2 (not in its 34-paper set as far as our note
  records).
- Whether it beats the inverse SOTA on a comparable protocol: unknown, with no evidence either way. The
  independent decoy result suggests weak isomer discrimination.

**Inference cost.**
- Not reported for retrieval.
- Training costs 144 h pretraining + 24 h fine-tuning per CE model on 3x RTX 6000 Ada, about 500 GPU-h
  per CE level and about 1,500 GPU-h for the three levels, excluding the isomer stage. The stage-2 time
  is not stated.
- Candidate embeddings precompute (SSFDB), so serving is one spectrum pass per CE model plus a matrix
  product.

## Limitations and caveats

Authors' concessions (SI):
- Performance depends on database coverage. CASMI 2022 compounds absent from CSU-MS2-DB get only
  analogues at top-1 (Fig. S20).
- SIRIUS could not generate features for some library compounds, including 15 targets, so the SIRIUS
  comparison excluded them (Text S5).

Our concerns:
1. **Forbidden data.** Fine-tuning uses NIST23. The isomer stage uses ICEBERG simulations from an
   unspecified (likely NIST-trained) checkpoint. Pretraining uses CFM-ID 4.0, which is trained on
   METLIN. The released checkpoints are unusable for us.
2. **The headline test is easy and possibly leaky.**
   - It is a 1% random hold-out of the same NIST23 + MassSpecGym pool, possibly at the spectrum level.
     Without the main text we cannot rule out other spectra of the same compound in training.
   - Decoys are random PubChem molecules within 10 ppm.
   - 75.45 R@1 there coexists with 7-20% top-1 on independent CASMI isomer-decoy sets.
3. **Negatives match serving only in stage 2.** Stage 2 is the only formula-matched stage, and it uses
   simulated spectra. The fine-tuning objective never sees the same-formula rivals met at serving, and
   duplicate positives in a batch are pushed apart.
4. **Collision-energy blending is ad hoc.** Inverse-distance weights over three band models, with a
   division-by-zero edge case. There is no learned combination and no multi-CE spectrum fusion.
5. **No sqrt or log intensity transform** with linear base-peak normalisation. Yet removing peaks below
   5% costs about 11 R@1, so low peaks matter even under a representation that underweights them.
6. **Main text unavailable to us.** Split policy, external-test protocols, CASMI 2022 numbers and
   significance are unknown. Numbers read from SI plots are approximate.

## Relevance to CASMI

- **Same-formula grouping helped the most.** The isomer-specific stage (same-formula isomers in one
  batch, ICEBERG-simulated spectra) is the largest single gain in their SI: about +6 R@1, from about 69 to
  about 75 (Fig. S10). This is outside evidence for our gap that no scorer trains against the rivals it
  meets at serving.
  - Our version is cleaner: our forward model F, or a data-safe simulator, can render spectra for our own
    generated near-isomers, and the inverse or joint scorer can be trained listwise within each
    formula/candidate group, on real spectra wherever they exist.
  - Their gain is measured against random PubChem decoys. Against curated near-isomers, the MS2MetGAN
    decoy numbers suggest the stage did not deliver robust isomer discrimination. That is an inference
    from a cross-paper comparison, not a controlled result.
- **Peak truncation.**
  - The low-intensity ablation (−11 R@1 when peaks below 5% are dropped) is direct evidence on our
    measured fact that one scorer reads about 68% of the sqrt-intensity weight.
  - The magnitude will not transfer exactly: their test is random-decoy and their input is
    linear-normalised. But the direction supports reading the full peak list.
- **Collision energy.**
  - Per-band models with score blending are a crude form of multi-CE use. For CASMI, where we read only
    the first CE in one scorer, the better design is to condition one model on CE and fuse per-CE
    evidence (sum of per-CE log-likelihoods, or a set encoder over all CEs). Training three separate
    models triples cost and splits the data.
  - CSU-MS2 gives no measurement of the benefit of multi-CE fusion itself.
- **Augmentation for simulated spectra** (intensity jitter ±30%, low-peak dropout, noise peaks) gave about
  +4 R@1 on top of 3M simulated pairs. It is cheap to adopt if we pretrain an inverse model on F- or
  GLACIER-simulated spectra. The ±30% figure is motivated by replicate variability up to 3.2x on a single
  fragment (Fig. S3).
- **Structure DB.** CSU-MS2-DB is a merged 23-source structure set (includes HMDB, NPAtlas, KNApSAcK,
  TCMSP, PMhub, PMN). It could be a candidate-coverage check against our PubChem/COCONUT/LOTUS pool.
  HMDB and NPAtlas are allowed now. Check KEGG and DrugBank licence terms before use. The SSFDB
  embeddings themselves come from a NIST-trained model and are unusable.
- **What it predicts for us** (extrapolation): a CLIP-style dual encoder with pooled graph embeddings and
  random negatives will rank random same-mass decoys well and same-formula near-isomers poorly. That
  matches the independent decoy results and argues against adopting this architecture as our inverse
  scorer. The training-curriculum idea (formula-grouped negatives on simulated spectra) is the part worth
  taking.

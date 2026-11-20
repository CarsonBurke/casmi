# MassSpecGym in the Wild: Uncovering and Correcting Evaluation Pitfalls in AI-Driven Molecule Discovery

| | |
|---|---|
| Authors, venue, year | Hongxuan Liu, Roman Bushuiev, Ivy Lightheart (equal), Mrunali Manjrekar, Anton Bushuiev, Magdalena Lederbauer, Filip Jozefov, Yinkai Wang, Soha Hassoun, Josef Sivic, James Taylor, Runzhong Wang, David Healey, Tomáš Pluskal, Connor W. Coley (MIT, IOCB Prague, CTU Prague, Enveda, Tufts); arXiv preprint v1 17 Jun 2026, **v2 29 Oct 2026 (this entry)**; no venue stated |
| Links | arXiv 2606.19624 (https://arxiv.org/abs/2606.19624); MassSpecGym v1.5 https://github.com/pluskal-lab/MassSpecGym (MIT); data, decoder corpora and 1B FRIGID set https://huggingface.co/datasets/roman-bushuiev/MassSpecGym; corrected MIST https://github.com/coleygroup/MIST; reproductions (MolForge, decoder-leakage inference) https://github.com/harrylaucngd/msms-models; nearest-neighbour audit https://github.com/coleygroup/Audit_ML_MS_Analysis |
| Full text | [full/massspecgym-wild.md](full/massspecgym-wild.md) (v2) |
| Task | benchmark (audit of MassSpecGym evaluation practice; corrected leaderboards; MassSpecGym v1.5) |
| Input → output | 34 papers using MassSpecGym (26 reporting benchmark results) → taxonomy of evaluation failures, controlled reproductions, corrected retrieval and de novo leaderboards, pinned metrics and data-safe components |

## Version changes (2026-11-19): v1 → v2

v2 replaces the encoder used in every controlled experiment. The new reference encoder is **MIST 4M-aug**: MIST
trained on the MassSpecGym training spectra plus GLACIER-simulated spectra of the official MassSpecGym v1.0 4M
molecules (MCES > 2 from test; 3,922,525 molecules, 78,450,500 synthetic pairs), with GLACIER trained on the
training split only. v2 reclassifies the v1 "leakage-free" MIST vFRIGID (53.76% hit@1) as test-informed: its
ICEBERG augmentation pool was PubChem molecules chosen to resemble the test set (Sec. 4.2, citing FRIGID v3
App. B.2.3). Every number that depended on vFRIGID or vDiffMS moved.

| Change | v1 | v2 | Where |
|---|---|---|---|
| Papers with issues | at least 17 of 26 | at least 18 of 26 (Abstract, Sec. 1); Fig. 1 bars still sum to 17 flagged, 9 clean, 8 dataset-only | Abstract, Sec. 1, Fig. 1 |
| Simulator-leakage experiment | ICEBERG; 435,072 PubChem molecules (+2,998 test); 4 settings | **GLACIER**; MSG-4M (+2,998 test); 5 settings, crossing simulator split (train vs train+val+test) with pool (with vs without test) | Sec. 4.2, Table 1, A.2.1 |
| Leakage-free augmented MIST | Setting 3, Tanimoto 0.581, hit@1 53.76% (vFRIGID) | Setting 4, **0.433, 40.31%** (4M-aug). Leaky settings 47.01 / 43.42 / 43.16% | Table 1 |
| New claim | | Choosing the augmentation pool with test-set structural information is leakage even if exact test structures are excluded; FRIGID 18.29% → 9.05% | Sec. 4.2 |
| Decoder-leakage gradient | MolForge decoders, MIST vDiffMS-era encoder (threshold 0.172, beam search), 17,082 spectra; 50M exclude_exact 11.6 / 12.8% | New decoder (12-layer, d768, char SMILES, Morgan-4096 + formula cross-attention) with MIST 4M-aug, 100 samples ranked by frequency, all 17,556 spectra; 50M exclude_exact **9.50 / 11.39%** | Table 7 (was Table 6), A.1.2 |
| Similarity-stratified accuracy | Fig. 2a, figure only, similarity to pretraining set | Fig. 2a recomputed: similarity to the union of encoder augmentation pool, MSG train and all decoder corpora; per-compound (2,997 compounds); 95% BCa CIs | Fig. 2a, A.1.2 |
| Mass-based track (Table 2) | data-safe MIST-CF top-1: 26.64%; ground-truth formula 51.45% | **32.14%**; test-only 33.55; train-and-test 36.49; ground truth 52.84. 99.9% BCa CIs now printed | Table 2 |
| Top-5 formula variants | data-safe max 28.23% | 32.36% | Table 9 (was Table 8) |
| Retrieval leaderboard | Nearest Neighbor† 9.58% | **13.13%** (subformula NN, same-formula restricted) | Table 3 |
| Retrieval rows added | | MIST 4M-aug 40.31%; GLACIER forward retrieval 39.47%; "Auxiliary data" column | Table 3 |
| Retrieval rows removed | MIST vDiffMS 46.42, DiffMS gen. retrieval 32.29, MolForge gen. retrieval 39.09, MIST vFRIGID 53.76, FRIGID gen. retrieval 45.27 | gone | Table 3 |
| MIST + MolForge table | "corrected" 10.73% (vDiffMS, B=1) vs inflated 31.75% (B=24) | 4M-aug **3.29% / 5.65%** is the corrected row; both vDiffMS rows (B=1 10.73%, B=24 31.75%) gray | Table 4 |
| De novo leaderboard | App. A.3 Table 9; FRIGID 18.29 / 22.00 leads | Sec. 6.2 **Table 5**; FRIGID (4M-aug) **9.05 / 12.23** leads; FRIGID-base 8.21 / 9.82; FRIGID arXiv v2 row gray | Table 5 |
| Leaderboard rows added | | SMILES Transformer, SELFIES Transformer, random generation (all 0%); MSAnchor 2.68 / 4.67 | Table 5 |
| Leaderboard rows changed | MS-BART 1.07 / 1.11; MolForge corrected 10.73 / 14.48 | MS-BART **1.26 / 1.28** (2D InChIKey, from its App. C); MolForge corrected **3.29 / 5.65** | Table 5 |
| Leaderboard footnotes | | Auxiliary-data footnotes; MCES of MSNovelist, Neuraldecipher and DiffMS recomputed with threshold 15 (explains the v1 MCES discrepancy); scope "methods first reporting before 1 May 2026" | Table 5 caption |
| Metric-sensitivity table | DiffMS predictions; InChIKey-14 = full InChIKey (2.46%) | **FRIGID 4M-aug predictions**: InChIKey-14 9.05 / 12.23% vs full InChIKey **4.97 / 6.80%**; MCES thld 100 gives 37.99 vs 12.60 | Table 11 (was Table 10) |
| New appendix: nearest-neighbour audit | | Khoo and Barzilay skipped queries with no same-formula training spectrum and used leaky custom splits; Table 10 coverage | A.3, Table 10 |
| Review appendix | LLM review guide text, with impact numbers inconsistent with Table 4 (">90%", "10.73% to 28.50%") | Replaced by a description of the GitHub Actions submission workflow and two example figures; the inconsistent numbers are gone | A.8, Figs. 3-4 |
| Padding-mask "subtle discarded-mask" variant | mentioned in the guide | not mentioned | Sec. 6.1.1 |

The de novo leaderboard still excludes MS-GPT, DualLGD, CoRe-Gen and GEMS (first reported after 1 May 2026). The
authors say the absolute changes "do not substantially alter relative ranking". That holds among methods on their
own older encoders, but it does not hold for MIST + MolForge, which fell from second (10.73%) to below FRIGID-base
(3.29%).

## Claim in one paragraph

An audit of the first year of MassSpecGym use (papers before 1 May 2026) finds evaluation issues in at least 18 of
26 papers reporting MassSpecGym benchmark results (Abstract, Sec. 1; Fig. 1 still shows 17). The failures fall
into three groups. (i) Data leakage: through external decoder pretraining data with close test analogs;
simulator-augmented encoder training (a simulator trained on test, test molecules in the synthetic corpus, or an
augmentation pool chosen to resemble test); and formula annotators (ground-truth or leaky formulas used in the
mass-based track). (ii) Shortcut learning in retrieval: non-canonical ground-truth SMILES versus RDKit-canonical
decoys, and PubChem popularity or stereo-annotation biases. (iii) Implementation bugs and metric divergence: a MIST
attention padding-mask bug, an unreproducible MIST (vDiffMS) checkpoint, and inconsistent InChIKey, Tanimoto and
MCES implementations. For de novo generation, with a data-safe encoder (MIST 4M-aug) the 31.75% top-1 MIST +
MolForge result becomes 3.29%, and FRIGID becomes 9.05% (from 18.29%). FRIGID still leads the corrected
formula-known leaderboard (Table 5). MassSpecGym v1.5 ships the fixes and a data-safe model zoo.

## Method

The paper combines three kinds of evidence (Sec. 3):
1. A literature and code audit of task setting, data provenance, external components, metric definitions and checkpoints.
2. Controlled reproductions and ablations: decoder pretraining with graded test exclusion; GLACIER-augmented MIST
   with or without test leakage; MIST-CF trained with or without test spectra; metric variants recomputed on fixed
   predictions.
3. Adversarial and spectrum-blind stress tests for retrieval.

Key experimental setups:
- **Decoder leakage (Sec. 4.1, App. A.1).**
  - Decoder: SMILES Transformer, 12 layers, hidden 768, 12 heads, character tokens, max length 256. Conditioned on
    4096-bit Morgan and the formula via a two-layer fingerprint encoder and cross-attention every two layers.
    AdamW (0.9, 0.95), batch 1,024, weight decay 0.01, peak LR 3e-4, cosine. 15 / 8 / 3 epochs for 2.5M / 10M / 50M;
    8 RTX PRO 6000 GPUs, 1.5-6 h per model (A.1.2).
  - Corpora: 2.5M from DSSTox + HMDB + COCONUT + MOSES ("commonly used in prior work"); 10M and 50M sampled from
    about 1B ZINC20 + UniChem molecules. Each in six variants:
    - include_all (all 3,170 unique test molecules inserted)
    - include_half (1,585 inserted)
    - exclude_exact (InChIKey-14)
    - exclude_tani080, exclude_tani070, exclude_tani060 (max ECFP4 r2/2048 Tanimoto to any test molecule below the
      threshold, replaced from the same source)
  - Inference: MIST 4M-aug probabilities thresholded at 20 equally spaced values (density-calibrated so mean on-bits
    span 1.5x to 0.95x the reference) × 5 samples = 100 candidates; formula-filtered; ranked by generation frequency,
    ties broken by Tanimoto to the queries. All 17,556 test spectra. Only Acc@1 and Acc@10; no MCES.
- **Simulator leakage (Sec. 4.2, App. A.2).** GLACIER is trained on the MSG train split, or on train + val + test.
  It simulates the MSG-4M pool (3,922,525 molecules × 5 collision energies × 2 instruments × 2 adducts =
  78,450,500 pairs), optionally plus 2,998 test molecules. MIST is trained on experimental plus synthetic data
  (478,850 steps; 8,192 synthetic + 300 experimental per batch; 1 GPU, about 12 h; A.2.2). Evaluated by
  fingerprint Tanimoto and formula-known retrieval hit@1.
- **Formula leakage (Sec. 4.3, App. A.2.3).** MIST-CF is retrained on train only, test only, and train + test.
  SIRIUS decomposition generates candidates, a fast filter keeps up to 256, and the top-1 (or top-5) formula is fed
  to MIST for mass-based retrieval.
- **Nearest-neighbour audit (App. A.3).** Re-implementation of the subformula nearest-neighbour baseline (Table 3
  row, 13.13%), and an analysis of Khoo and Barzilay's evaluation.
- **Metric sensitivity (App. A.7):** identical FRIGID (4M-aug, 10 refinements) predictions re-scored with metric
  variants.

## Data

- Benchmark under audit: MassSpecGym (MCES >= 10 train/val/test split; formula-known "bonus" track vs mass-based track).
- Forbidden-data flags:
  - The 2.5M decoder corpus (the DiffMS/MolForge-style "combined" set, and the released 2.5M data-safe set)
    contains **HMDB**. It is hosted as huggingface.co/datasets/harrylau/ms-gpt-18 (A.1.1 footnote).
  - The released 50M data-safe set is drawn from ZINC20 + UniChem. UniChem lists HMDB as a source (see
    [frigid](frigid.md)), so check before use. The released 1B FRIGID set (SAFE-GPT: ZINC20 + UniChem) has the same
    issue and is only InChIKey-disjoint from test.
  - No NIST, NPAtlas or NPASS use is described.
- Released resources (Sec. 7):
  - Uniformly RDKit-canonicalized candidates.
  - 2.5M and 50M decoder pretraining sets excluding test analogs at Tanimoto >= 0.7, plus the 1B FRIGID set.
  - Data-safe MIST (4M-aug and no-augmentation checkpoints), MIST-CF (plus fast filter), ICEBERG, GLACIER and DreaMS.
  - Corrected MIST implementation; pinned metrics.
  - An automated submission-review workflow (A.8).

## Results

### Pitfall catalogue (every issue relevant to de novo evaluation, with the paper's evidence)

1. **Decoder pretraining leakage (Sec. 4.1).**
   - Fingerprint → molecule decoders are typically trained on large corpora with test molecules excluded only by
     exact 2D InChIKey, much weaker than the MCES >= 10 split.
   - Fig. 2a (50M exclude_exact decoder with MIST 4M-aug; per-compound top-1 by maximum Tanimoto to the union of
     encoder and decoder training sets; values read from the figure):

| Max Tanimoto bin | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 |
|---|---|---|---|---|---|---|---|
| n compounds | 2 | 59 | 252 | 579 | 886 | 831 | 388 |
| top-1 (approx.) | 0 | 0.005 | 0.005 | 0.03 | 0.055 | 0.077 | 0.11 |

   - Only 313 of 2,997 test compounds (10%) have no training-set neighbour at Tanimoto >= 0.6, and on those the
     decoder is essentially never right. Accuracy rises about 20x from the 0.5-0.6 bin to the 0.9-1.0 bin.
   - Example: a near-memorized reconstruction of a test molecule from a poor encoder fingerprint (Tanimoto 0.61) via a
     pretraining neighbour at Tanimoto 0.98, differing at a single bit that the encoder gets right (Fig. 2b).
   - Recommendation: exclude exact test matches always. For generalization claims, also exclude analogs at Tanimoto
     >= 0.7 or MCES < 10, and report accuracy stratified by similarity to the training sets.
   - Table 7 (Acc@1 / Acc@10, new decoder + MIST 4M-aug, formula known, 17,556 spectra):

| Corpus | include_all | include_half | exclude_exact | exclude_tani080 | exclude_tani070 | exclude_tani060 |
|---|---|---|---|---|---|---|
| 2.5M | 8.26/9.76% | 7.16/8.51% | 7.95/9.20% | 7.60/9.02% | 6.41/7.49% | 6.04/7.89% |
| 10M | 8.93/10.30% | 9.06/10.51% | 9.15/10.78% | 8.75/10.01% | 8.60/10.05% | 8.19/9.68% |
| 50M | 9.56/11.24% | 9.57/11.33% | 9.50/11.39% | 9.28/10.75% | 8.99/10.84% | 8.87/10.38% |

   Table 6 (molecules removed relative to exclude_exact):

| Corpus | exclude_tani080 | exclude_tani070 | exclude_tani060 |
|---|---|---|---|
| 2.5M | 2,174 | 5,939 | 22,504 |
| 10M | 559 | 1,633 | 6,495 |
| 50M | 2,666 | 7,946 | 32,070 |

   Insertions are 1,585 (half) and 3,170 (all). The 2.5M corpus "has a much higher concentration of close structure
   analogs" than ZINC/UniChem samples. Reading Table 7: removing analogs at Tanimoto >= 0.6 costs 1.9 pt top-1 at
   2.5M but only 0.6 pt at 50M. Inserting the test molecules themselves gains at most 0.3 pt. With a weak encoder
   (fingerprint Tanimoto 0.433), the decoder cannot exploit memorised truths it cannot address. This
   exact-memorisation effect is far smaller than in v1 (14.1% include_all at 10M).

2. **Simulator augmentation leakage (Sec. 4.2).** Table 1 (MIST trained on GLACIER-augmented data; MSG test;
   retrieval is formula-known):

| # | GLACIER trained on | Augmented molecules | MIST fingerprint Tanimoto | MIST retrieval hit@1 | Status |
|---|---|---|---|---|---|
| 1 | MSG train + val + test | MSG-4M + MSG test | 0.475 | 47.01% | gray |
| 2 | MSG train + val + test | MSG-4M | 0.449 | 43.42% | gray |
| 3 | MSG train | MSG-4M + MSG test | 0.447 | 43.16% | gray |
| 4 | MSG train | MSG-4M | 0.433 | 40.31% | leakage-free (MIST 4M-aug) |
| 5 | MIST, no augmentation | - | 0.262 | 9.57% | original |

   - Leaky simulator training and leaky augmentation targets have comparable effects (Settings 2 and 3, +2.9-3.1 pt).
   - Leakage-free augmentation alone takes MIST retrieval from 9.57% to 40.31%. This is the largest single
     legitimate gain anywhere in the paper.
   - Test-informed pool selection: the earlier FRIGID MIST was trained with ICEBERG spectra of PubChem molecules
     selected to resemble the test molecules. FRIGID top-1 fell from 18.29% (arXiv v2) to 9.05% with 4M-aug.
   - Recommendation: use only simulators trained on the benchmark's train split; keep test molecules out of
     synthetic corpora; do not use test-set structure to choose the augmentation pool.

3. **Formula leakage into the mass-based track (Sec. 4.3).**
   - Some methods assume known formulas yet report on the mass-based track, and a formula annotator trained on test
     spectra leaks ground truth.
   - Table 2 (mass-based retrieval; 99.9% BCa CIs omitted here):

| Method | Hit@1 | Hit@5 | Hit@20 | MCES@1 |
|---|---|---|---|---|
| Random | 0.43 | 2.01 | 7.99 | 30.91 |
| Random w/ ground-truth formula (gray) | 12.98 | 39.09 | 71.33 | 12.46 |
| MIST (MIST-CF top-1 formula, data-safe) | 32.14 | 45.32 | 60.92 | 15.64 |
| MIST (MIST-CF test-only top-1) (gray) | 33.55 | 47.85 | 62.12 | 14.75 |
| MIST (MIST-CF train-and-test top-1) (gray) | 36.49 | 50.60 | 65.60 | 13.66 |
| MIST (ground-truth formula) (gray) | 52.84 | 69.86 | 84.17 | 7.28 |

   - MIST is now the 4M-aug encoder (v1 used a different MIST; 26.64% data-safe). A leaky annotator adds 4.35 pt
     (13.5% relative); the ground-truth formula adds 64.4% relative.
   - MIST-CF formula accuracy on MSG (Table 8, top-1 / top-5): train only 50.5% / 73.2%; train + test 59.0% / 80.5%;
     test only 66.5% / 84%.
   - Table 9 gives top-5-formula variants. The data-safe element-wise-max variant reaches hit@1 32.36%.
   - The same transitive leakage "can also affect the de novo challenge".
   - Recommendation: if ground-truth formulas are used at training or inference, report on the formula-based track.

4. **Canonicalization shortcut in retrieval (Sec. 5.1).**
   - Ground-truth SMILES keep repository formatting, while decoys are RDKit-canonical. Models can detect the odd
     SMILES out.
   - Table 3, inflated → corrected hit@1:
     - DreaMS + ChemBERTa alignment: 82.41% → 6.70%
     - ChemFormer two-stage retrieval: 63.89% → 7.60%
     - Spectrum-blind ChemBERTa SMILES classifier: 99.66% → 8.20%
   - Fixed in v1.5.

5. **Candidate-set ranking biases (Sec. 5.2).**
   - Spectrum-blind PubChem default order (by CID deposition count) gives 49.98% hit@1. Ranking by number of
     annotated chiral atoms gives 4.88% hit@1, on par with simple learnable fingerprint baselines.
   - Not fixed in v1.5; open problem. Concurrent work (Gupta and Skinnider) uses property-matched decoys.
   - Recommendation: test with a constant (masked) spectrum input.

6. **MIST padding-mask bug (Sec. 6.1.1).** The batched MIST attention in the original MIST and DiffMS code did
   `attn += attn_mask` with a raw boolean mask. Padding tokens therefore got a +1 offset instead of -inf, which
   affects training and inference with padded batches. Fixed in v1.5 (github.com/coleygroup/MIST). The DiffMS repo
   fixed it on 2026-03-10 (commit 50b692c5, issue #25; our check, not from the paper).

7. **Unreproducible MIST (vDiffMS) checkpoint (Sec. 6.1.2).**
   - The released DiffMS MIST checkpoint, at least in batched mode, gives fingerprints "consistent with patterns of
     data leakage or contamination". The authors could not reproduce it from the documented recipe.
   - It was reused by MIST + MolForge and other de novo pipelines.
   - Table 4 (formula-known de novo, MIST + MolForge re-implemented):

| Setting | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | MIST Tanimoto |
|---|---|---|---|---|---|---|---|
| MIST 4M-aug + MolForge† | 3.29% | 31.77 | 0.31 | 5.65% | 16.67 | 0.40 | 0.433 |
| MIST vDiffMS + MolForge†, batch size 1 (gray) | 10.73% | 22.15 | 0.37 | 14.48% | 17.88 | 0.41 | 0.457 |
| MIST vDiffMS + MolForge†, batch size 24 (gray) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 | 0.812 |

   - v2 greys the B=1 vDiffMS row too (v1 called it "corrected"). The vDiffMS checkpoint at B=1 has a higher
     fingerprint Tanimoto than 4M-aug (0.457 vs 0.433) and over 3x the MolForge top-1. Whether that reflects
     contamination or a better recipe is not stated; the authors only say it cannot be reproduced.
   - The vDiffMS-dependent retrieval rows were removed from Table 3.
   - Independent corroboration (not from this paper): CoRe-Gen (arXiv 2605.12980, App. B, Table 7) reports that
     swapping only the encoder from an independently trained MIST to the released DiffMS MSG checkpoint raises its MSG
     top-1 / top-10 from 1.23% / 2.67% to 20.02% / 22.45%.

8. **Metric implementation divergence (Sec. 6.2, App. A.6-A.7).**
   - Pinned definitions:
     - InChIKey accuracy on the first 14 characters (connectivity) only.
     - Tanimoto on ECFP4 Morgan r=2, 2048 bits.
     - MCES via myopic-mces with threshold=15 and always_stronger_bound=True (stereo stripped).
     - Close match = RDKit-fingerprint (not Morgan) Tanimoto >= 0.675; meaningful match >= 0.40.
     - Report means with 99.9% BCa bootstrap CIs (20,000 resamples).
   - Table 11 (same FRIGID 4M-aug predictions, formula-known de novo, all 17,556 spectra; top-1 / top-10; CIs
     omitted):

| Metric | Variant | Top-1 | Top-10 |
|---|---|---|---|
| Accuracy | InChIKey-14 (reference) | 9.05% | 12.23% |
| Accuracy | Full InChIKey | 4.97% | 6.80% |
| Tanimoto | Morgan r=2, 1024b | 0.3969 | 0.4435 |
| Tanimoto | Morgan r=2, 2048b (reference) | 0.3873 | 0.4328 |
| Tanimoto | Morgan r=2, 4096b | 0.3827 | 0.4276 |
| Tanimoto | Morgan r=3, 1024b | 0.3399 | 0.3871 |
| Tanimoto | Morgan r=3, 2048b | 0.3257 | 0.3712 |
| Tanimoto | Morgan r=3, 4096b | 0.3189 | 0.3635 |
| MCES | thld=100, bound=False | 37.99 | 28.90 |
| MCES | thld=15, bound=False | 12.56 | 11.32 |
| MCES | thld=15, bound=True (reference) | 12.60 | 11.41 |

   Full-InChIKey matching roughly halves FRIGID's accuracy (the paper gives no breakdown; presumably FRIGID outputs
   carry stereo that is often wrong). An MCES threshold of 100 triples the reported distance.

9. **Nearest-neighbour baseline evaluation (App. A.3, new in v2).**
   - Khoo and Barzilay's nearest-neighbour code skips test queries that have no same-formula training spectrum
     instead of counting them as misses. On their scaffold split it evaluates 6,571 of 16,042 spectra (40.96%).
   - Their custom splits leak: 95.3% of random-split and 14.3% of scaffold-split test spectra have the same molecule
     in training.
   - Table 10 (same-formula training coverage): released scaffold 6,571 / 16,042 (40.96%); released random 15,777 /
     16,250 (97.09%); official MassSpecGym 2,956 / 17,556 (16.84%).
   - Their repository history was overwritten on 30 Sep 2026; the authors keep a snapshot
     (Audit_ML_MS_analysis, branch original_repo_bkup).

### Corrected de novo leaderboard (Sec. 6.2, Table 5: MassSpecGym de novo, formula known "bonus")

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | Aux. data |
|---|---|---|---|---|---|---|---|
| SMILES Transformer | 0.00% | 79.39 | 0.03 | 0.00% | 52.13 | 0.10 | no |
| SELFIES Transformer | 0.00% | 38.88 | 0.08 | 0.00% | 26.87 | 0.13 | no |
| Random generation | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 | no |
| MIST + MSNovelist | 0.00% | 39.84 | 0.06 | 0.00% | 18.83 | 0.15 | yes (a) |
| Spec2Mol | 0.00% | 36.78 | 0.12 | 0.00% | 36.02 | 0.16 | no |
| MIST + Neuraldecipher | 0.00% | 22.93 | 0.14 | 0.00% | 21.76 | 0.16 | yes (a) |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 | yes (b) |
| MS-BART | 1.26% | 16.47 | 0.23 | 1.28% | 15.12 | 0.28 | yes (c) |
| DiffMS | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 | yes (a) |
| FOAM (DiffMS + PubChem) | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 | yes (a, d) |
| MSAnchor | 2.68% | 16.57 | 0.32 | 4.67% | 14.12 | 0.41 | yes (e) |
| MIST + MolForge† (corrected, 4M-aug) | 3.29% | 31.77 | 0.31 | 5.65% | 16.67 | 0.40 | yes (a, f) |
| MIST + MolForge† (inflated, batch size 24; gray) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 | yes (a, f) |
| FRIGID-base (MIST 4M-aug) | 8.21% | 13.16 | 0.38 | 9.82% | 11.65 | 0.43 | yes (f, g) |
| FRIGID (MIST 4M-aug) | 9.05% | 12.60 | 0.39 | 12.23% | 11.41 | 0.43 | yes (f, g) |
| FRIGID (arXiv v2; gray) | 18.29% | 13.49 | 0.43 | 22.00% | 11.65 | 0.47 | yes (f, g) |

Footnotes (auxiliary data): (a) MSNovelist, Neuraldecipher, DiffMS and MolForge decoders pretrained on the 2.8M
DiffMS fp2mol set, 2D-InChIKey-disjoint from test and validation. (b) MADGEN ranks scaffolds over the 256 formula-matched retrieval
candidates. (c) MS-BART pretrained on the MassSpecGym 4M MCES > 2 set. (d) FOAM seeds with DiffMS outputs and
formula-matched PubChem structures. (e) MSAnchor pretrained on SDBS and the Alberts multimodal set, excluding MCES
< 11 from test. (f) Gray rows use the earlier MIST checkpoints; corrected rows use 4M-aug on all 17,556 spectra.
(g) FRIGID decoder pretrained on the 1B SAFE-GPT corpus, InChIKey-disjoint only.

Notes on Table 5:
- Best per metric: FRIGID for top-1 accuracy, top-1 Tanimoto and top-10 accuracy; FOAM for top-1 MCES, top-10
  MCES and top-10 Tanimoto.
- Only MIST + MolForge and FRIGID are encoder-matched (4M-aug). DiffMS, FOAM, MSNovelist and Neuraldecipher keep
  their published numbers on the DiffMS-released MIST checkpoint, which this paper calls unreproducible. They are
  not greyed. Their MCES was recomputed with threshold 15.
- Sample budgets and ranking differ by method (DiffMS 100 samples ranked by frequency, MolForge sampling, FRIGID
  128 × 11 rounds). No common candidate budget.
- Scope: methods first reporting MassSpecGym results before 1 May 2026. MS-GPT, DualLGD, CoRe-Gen and GEMS are
  absent.

### Corrected retrieval leaderboard (Table 3, formula-known retrieval; hit@1 / hit@5 / hit@20 / MCES@1; CIs omitted)

| Method | Hit@1 | Hit@5 | Hit@20 | MCES@1 | Aux. data / status |
|---|---|---|---|---|---|
| Random | 3.06% | 11.35% | 27.74% | 13.87 | |
| Nearest Neighbor† | 13.13% | 26.56% | 44.30% | 12.45 | |
| DeepSets | 4.42% | 14.46% | 30.76% | 15.04 | |
| Fingerprint FFN | 5.09% | 14.69% | 31.97% | 14.94 | |
| DeepSets + Fourier | 6.56% | 16.46% | 33.46% | 14.14 | |
| MIST vMassSpecGym (no augmentation) | 9.57% | 22.11% | 41.12% | 12.75 | |
| JESTR | 11.82% | 33.48% | 61.46% | 11.71 | |
| MVP | 13.96% | 36.88% | 68.12% | 10.36 | |
| FLARE | 22.66% | 50.00% | 75.15% | 9.00 | |
| MIST 4M-aug | 40.31% | 58.87% | 73.02% | 7.62 | aux: MSG-4M synthetic spectra |
| ICEBERG (forward-model retrieval; imputed collision energies, A.5) | 36.18% | 60.70% | 78.83% | 6.61 | |
| GLACIER† (forward-model retrieval) | 39.47% | 63.50% | 80.46% | 6.53 | |
| (1) DreaMS + ChemBERTa (inflated / corrected) | 82.41% / 6.70% | 92.57% / 19.82% | 97.41% / 40.62% | 2.86 / 13.13 | inflated gray |
| (2) ChemFormer two-stage (inflated / corrected) | 63.89% / 7.60% | 70.52% / 19.12% | 75.86% / 39.31% | 5.39 / 13.23 | inflated gray |
| (3) ChemBERTa SMILES classifier (inflated / corrected) | 99.66% / 8.20% | 99.84% / 18.39% | 99.99% / 38.14% | 0.05 / 13.80 | inflated gray |
| (4) PubChem default ranking (spectrum-blind) | 49.98% | 54.13% | 61.04% | 7.43 | gray |
| (5) Ranking by number of chiral atoms (spectrum-blind) | 4.88% | 16.85% | 37.86% | 14.4 | gray |

A data-safe forward model (GLACIER, 39.47%) and a data-safe augmented inverse model (MIST 4M-aug, 40.31%) now tie
at hit@1. The forward model is better at hit@5 and hit@20 (63.50 vs 58.87; 80.46 vs 73.02) and on MCES@1.

## Limitations and caveats

- Conceded (Sec. 7):
  - Covers only the first year of adoption (34 papers).
  - The leakage-gradient experiments illustrate trends, and the thresholds (e.g. Tanimoto 0.7) may shift with other
    models and corpora.
  - The ranking bias in retrieval candidate sets remains unresolved.
- Reader cautions:
  - "At least 18 of 26" in the text vs 17 flagged in Fig. 1.
  - Table 5 mixes encoder-matched and copied rows. The copied DiffMS-family rows rely on the checkpoint the paper
    distrusts, but are not greyed.
  - The vDiffMS B=1 row (10.73%) beats the data-safe 4M-aug row (3.29%) under the same MolForge decoder. Without a
    reproduction of vDiffMS, it is not separated whether 4M-aug is a weaker encoder or vDiffMS is contaminated even
    at B=1.
  - The decoder-leakage experiments use one decoder family and report no MCES. Fig. 2a values are only in the figure.
  - The paper names neither the flagged papers nor the per-paper verdicts.
  - Several authors (Coley, Wang, Manjrekar, Lederbauer, Hassoun, Y. Wang) are authors of the audited
    DiffMS/FOAM/FRIGID/MADGEN, and FRIGID ends up the corrected leader. The paper does correct FRIGID's own v2
    number.

## Relevance to CASMI

- **Calibrates expectations.** With the formula known and a data-safe encoder, the best de novo exact-match rate on
  MassSpecGym is FRIGID 9.05% top-1 / 12.23% top-10. FRIGID-base gets 8.21 / 9.82, MIST + MolForge 3.29 / 5.65,
  and DiffMS (own encoder) 2.30 / 4.25 (Table 5). Any MassSpecGym de novo claim built on the DiffMS MIST checkpoint
  or the FRIGID v2 MIST should be distrusted. That covers MS-GPT and possibly others after May 2026.
- **Reach is set by neighbourhood, not by the decoder.** Fig. 2a shows top-1 near 0 when the truth's nearest
  training-set neighbour is below Tanimoto 0.6, and about 11% at 0.9-1.0. Table 7 shows that inserting the exact
  test molecules into the decoder corpus barely helps (<= 0.3 pt at 10M and 50M). The bottleneck is the
  encoder's fingerprint, which cannot address a memorised structure it does not predict. For our hidden truths
  absent from every DB (about .30 of hidden weight), a fingerprint-inverting generator should be expected to land
  mostly in the near-zero bins unless the truth has close DB analogs.
- **Augmentation is the legitimate lever.** Simulated spectra of a large structure pool took MIST retrieval from
  9.57% to 40.31% (Table 1). Choosing the pool near the test set added about another 9 pt de novo for FRIGID
  (18.29 vs 9.05). For us, choosing the pool from our DB and the edit neighbourhoods of retrieved candidates is
  allowed (no truth is used), and it is the mechanism that produced the largest measured gains in this literature.
- **Forward vs inverse verification.** A data-safe forward model (GLACIER) ranks about as well as the best inverse
  model at hit@1 and better at hit@20 (Table 3). That supports keeping a forward-model term as a verifier of
  generated candidates, where the inverse model is the thing being inverted.
- **Hygiene for our pipeline:**
  - Fingerprint encoders must mask padding with -inf. Audit any MIST-derived code we use.
  - Any decoder or simulator we train must exclude our validation truths and their close analogs (Tanimoto >= 0.7),
    not just exact InChIKey matches. Augmentation pools must not be chosen using validation truths.
  - Our scoring matches the pinned InChIKey-14 convention. Table 11 shows full-InChIKey scoring would halve a
    stereo-emitting generator's accuracy.
- **Shortcut warning for our reranker:** candidate-set priors (PubChem popularity, stereo annotation counts, SMILES
  formatting) can produce large spurious gains. Spectrum-blind PubChem order gives 49.98% hit@1 on formula-known
  MassSpecGym retrieval. Prior features may legitimately help on CASMI (whose truths are also "known" compounds),
  but ablating the spectrum (constant input) on our validation set would show how much of our reranker is spectral
  reasoning versus prior.
- **Data:** Wild's 2.5M data-safe decoder set contains HMDB and is forbidden for us. The 50M and 1B sets
  (ZINC20 + UniChem) need a provenance check (UniChem includes HMDB). The v1.5 data-safe MIST, MIST-CF, ICEBERG
  and GLACIER are trained on the MassSpecGym training split, and MIST 4M-aug on the MSG 4M molecule set. They are
  potentially usable (MIT repo), but check the MassSpecGym data provenance against our forbidden list first.

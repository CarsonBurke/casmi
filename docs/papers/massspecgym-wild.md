# MassSpecGym in the Wild: Uncovering and Correcting Evaluation Pitfalls in AI-Driven Molecule Discovery

| | |
|---|---|
| Authors, venue, year | Hongxuan Liu, Roman Bushuiev, Ivy Lightheart (equal), Mrunali Manjrekar, Anton Bushuiev, Magdalena Lederbauer, Filip Jozefov, Yinkai Wang, Soha Hassoun, Josef Sivic, James Taylor, Runzhong Wang, David Healey, Tomáš Pluskal, Connor W. Coley (MIT, IOCB Prague, CTU Prague, Enveda, Tufts); arXiv preprint v1 17 Jun 2026 (only version as of 2026-10-09); no venue stated |
| Links | arXiv 2606.19624 (https://arxiv.org/abs/2606.19624); MassSpecGym v1.5 https://github.com/pluskal-lab/MassSpecGym (MIT); re-canonicalized data https://huggingface.co/datasets/roman-bushuiev/MassSpecGym; MIST-MolForge integration https://github.com/harrylaucngd/MIST-MolForge; ICEBERG-augmented MIST https://github.com/coleygroup/FRIGID/tree/MIST-FRIGID |
| Full text | [full/massspecgym-wild.md](full/massspecgym-wild.md) |
| Task | benchmark (audit of MassSpecGym evaluation practice; corrected leaderboards; MassSpecGym v1.5) |
| Input → output | 34 papers using MassSpecGym (26 reporting benchmark results) → taxonomy of evaluation failures, controlled reproductions, corrected retrieval and de novo leaderboards, pinned metrics and data-safe components |

## Claim in one paragraph

An audit of the first year of MassSpecGym use (papers before 1 May 2026) finds evaluation issues in at least 17 of 26 papers reporting MassSpecGym benchmark results (Abstract, Sec. 1, Fig. 1). The failures fall into three groups. (i) Data leakage: through external pretraining data (decoder corpora with close test analogs), simulator-augmented training (ICEBERG trained on or generating for test molecules), and formula annotators (ground-truth or leaky formulas used in the mass-based track). (ii) Shortcut learning in retrieval: non-canonical ground-truth SMILES versus RDKit-canonical decoys, and PubChem popularity or stereo-annotation biases. (iii) Implementation bugs and metric divergence: a MIST attention padding-mask bug, an unreproducible MIST (vDiffMS) checkpoint, and inconsistent InChIKey/Tanimoto/MCES implementations. The headline consequence for de novo generation: the 31% top-1 MIST+MolForge result drops to 10.73% when corrected, and FRIGID (18.29% top-1) leads the corrected formula-known leaderboard (Table 9). MassSpecGym v1.5 ships the fixes.

## Method

The paper combines three kinds of evidence (Sec. 3):
1. A literature and code audit of task setting, data provenance, external components, metric definitions and checkpoints.
2. Controlled reproductions and ablations: decoder pretraining with graded test exclusion; ICEBERG-augmented MIST with or without test leakage; MIST-CF trained with or without test spectra; metric-variant recomputation on fixed predictions.
3. Adversarial and spectrum-blind stress tests for retrieval.

Key experimental setups:
- Decoder leakage (Sec. 4.1, App. A.1). MolForge SMILES decoders (4096-bit Morgan input; batch 512; Adam; Noam-with-restarts; bf16) are trained on 2.5M molecules (DSSTox + HMDB + COCONUT + MOSES, "commonly used in prior work") and on 10M and 50M molecules (ZINC20 + UniChem, about 1B pool), each in six variants:
  - include_all (all 3,170 unique test molecules inserted)
  - include_half (1,585 inserted)
  - exclude_exact (InChIKey-14)
  - exclude_tani080, exclude_tani070, exclude_tani060 (max ECFP4 r2/2048 Tanimoto to any test molecule below the threshold)
  
  All are paired with the same MIST encoder (threshold 0.172, beam search) and evaluated on the formula-known de novo test set minus 474 spectra with atoms outside {C, O, P, N, S, Cl, F, H} (17,082 spectra, 2,905 molecules). Only Acc@1 and Acc@10 are reported, not MCES.
- Simulator leakage (Sec. 4.2, App. A.2). ICEBERG is trained on the MSG train split, or on train + test. It simulates 435,072 PubChem structures (test excluded; 2,333,510 spectra), optionally plus 2,998 test molecules at 10/20/30/40/50 eV (14,990 spectra). MIST is trained with 8% experimental and 92% synthetic data, and evaluated on fingerprint Tanimoto and formula-known retrieval hit@1.
- Formula leakage (Sec. 4.3, App. A.2.3). MIST-CF is retrained on train only, test only, and train + test. SIRIUS decomposition generates candidates, a fast filter keeps up to 256, and the top-1 (or top-5) formula is fed to MIST for mass-based retrieval (candidates not filtered by formula).
- Metric sensitivity (App. A.7): identical DiffMS predictions are re-scored with metric variants.

## Data

- Benchmark under audit: MassSpecGym (MCES >= 10 train/val/test split; formula-known "bonus" track vs mass-based track).
- Forbidden-data flags:
  - The 2.5M decoder corpus (the DiffMS/MolForge-style "combined" set, and the released 2.5M data-safe set) contains **HMDB**.
  - The released 50M data-safe set is drawn from ZINC20 + UniChem. UniChem is a cross-reference of many sources; whether it includes HMDB/NPAtlas-derived structures is not stated, so check before use.
  - No NIST, NPAtlas or NPASS use is described.
- Released resources (Sec. 7):
  - Uniformly RDKit-canonicalized candidates.
  - 2.5M and 50M decoder pretraining sets excluding test analogs at Tanimoto >= 0.7.
  - Data-safe MIST-CF (plus fast filter), ICEBERG and DreaMS.
  - Corrected MIST.
  - Pinned metrics.
  - An LLM-assisted submission-review workflow (App. A.8).

## Results

### Pitfall catalogue (every issue relevant to de novo evaluation, with the paper's evidence)

1. **Decoder pretraining leakage (Sec. 4.1).**
   - Fingerprint → molecule decoders are typically trained on large corpora with test molecules excluded only by exact 2D InChIKey, much weaker than the MCES >= 10 split.
   - Per-compound accuracy rises with the maximum Tanimoto to the pretraining set (Fig. 2a; values only in the figure).
   - Example: a near-memorized reconstruction of a test molecule from a poor encoder fingerprint (Tanimoto 0.61) via a pretraining neighbour at Tanimoto 0.98 (Fig. 2b).
   - Recommendation: exclude exact test matches always. For generalization claims, also exclude analogs at Tanimoto >= 0.7 or MCES < 10, and report accuracy stratified by similarity to pretraining.
   - Table 6 (Acc@1 / Acc@10, MIST + MolForge, formula known, 17,082 spectra):

| Corpus | include_all | include_half | exclude_exact | exclude_tani080 | exclude_tani070 | exclude_tani060 |
|---|---|---|---|---|---|---|
| 2.5M | 11.6/14.8% | 10.8/14.5% | 11.0/14.1% | 10.4/14.2% | 8.0/11.1% | 7.8/11.5% |
| 10M | 14.1/16.7% | 12.3/14.7% | 10.7/12.1% | 10.8/12.3% | 10.6/12.1% | 9.9/12.0% |
| 50M | 12.7/14.4% | 11.5/12.8% | 11.6/12.8% | 11.7/12.8% | 11.8/12.9% | 11.1/12.6% |

   Table 5 (molecules removed relative to exclude_exact):

| Corpus | exclude_tani080 | exclude_tani070 | exclude_tani060 |
|---|---|---|---|
| 2.5M | 2,174 | 5,939 | 22,504 |
| 10M | 559 | 1,633 | 6,495 |
| 50M | 2,666 | 7,946 | 32,070 |

   Insertions are 1,585 (half) and 3,170 (all). The authors note that the 2.5M corpus "has a much higher concentration of close structure analogs" than ZINC/UniChem samples.

2. **Simulator (ICEBERG) augmentation leakage (Sec. 4.2).** Table 1 (MIST trained on augmented data; MSG test; retrieval is formula-known):

| # | ICEBERG trained on | Augmented molecules | MIST fingerprint Tanimoto | MIST retrieval R@1 | Status |
|---|---|---|---|---|---|
| 1 | MSG train + test | PubChem + MSG test | 0.640 | 67.75% | inflated |
| 2 | MSG train | PubChem + MSG test | 0.617 | 63.85% | inflated |
| 3 | MSG train | PubChem | 0.581 | 53.76% | leakage-free |
| 4 | MIST, no augmentation | - | 0.262 | 9.57% | original |

   Recommendation: use only simulators trained on the benchmark's train split, and keep test molecules out of synthetic corpora. Test-time-tuning pipelines pretrained on simulated spectra that include ICEBERG generations are named as at risk (App. A.2.1).

3. **Formula leakage into the mass-based track (Sec. 4.3).**
   - Some methods assume known formulas yet report on the mass-based track, and a formula annotator trained on test spectra leaks ground truth.
   - Table 2 (mass-based retrieval; 99.9% bootstrap CIs omitted here):

| Method | Hit@1 | Hit@5 | Hit@20 | MCES@1 |
|---|---|---|---|---|
| Random | 0.43 | 2.01 | 7.99 | 30.91 |
| Random w/ ground-truth formula (gray) | 12.98 | 39.09 | 71.33 | 12.46 |
| MIST (MIST-CF top-1 formula, data-safe) | 26.64 | 38.47 | 54.90 | 16.41 |
| MIST (MIST-CF test-only top-1) (gray) | 31.39 | 43.32 | 57.63 | 14.44 |
| MIST (MIST-CF train-test top-1) (gray) | 35.15 | 47.97 | 62.89 | 13.04 |
| MIST (ground-truth formula) (gray) | 51.45 | 66.25 | 80.58 | 6.98 |

   - MIST-CF formula accuracy on MSG (Table 7, top-1 / top-5): train only 50.5% / 73.2%; train + test 59.0% / 80.5%; test only 66.5% / 84%.
   - Table 8 gives top-5-formula variants. The data-safe element-wise-max variant reaches hit@1 28.23%.
   - The same transitive leakage "can also affect the de novo challenge".
   - Recommendation: if ground-truth formulas are used at training or inference, report on the formula-based track. v1.5 provides a data-safe MIST-CF.

4. **Canonicalization shortcut in retrieval (Sec. 5.1).**
   - Ground-truth SMILES keep repository formatting, while decoys are RDKit-canonical. Models can detect the odd SMILES out.
   - Table 3, inflated → corrected hit@1:
     - DreaMS + ChemBERTa alignment: 82.41% → 6.70%
     - ChemFormer two-stage retrieval: 63.89% → 7.60%
     - Spectrum-blind ChemBERTa SMILES classifier: 99.66% → 8.2%
   - The appendix review guide says that even a rule-based check `smiles != Chem.MolToSmiles(Chem.MolFromSmiles(smiles))` gets ">99% Recall@1" on non-canonicalized data.
   - Fixed in v1.5.

5. **Candidate-set ranking biases (Sec. 5.2).**
   - Spectrum-blind PubChem default order (by CID deposition count) gives 49.98% hit@1. Ranking by number of annotated chiral atoms gives 4.88% hit@1, on par with simple learnable fingerprint baselines.
   - The appendix review guide says the PubChem frequency prior achieves ">90% Recall@1 on non-corrected datasets". This is inconsistent with Table 3's 49.98%.
   - Not fixed in v1.5; open problem. Concurrent work (Gupta & Skinnider) uses property-matched decoys.
   - Recommendation: test with a constant (masked) spectrum input.

6. **MIST padding-mask bug (Sec. 6.1.1).** The batched MIST attention in the original MIST and DiffMS code did `attn += attn_mask` with a raw boolean mask. Padding tokens therefore got a +1 offset instead of -inf, which affects training and inference with padded batches. The appendix also flags a "subtle" variant in which the -inf mask is built but discarded. Fixed in v1.5. The DiffMS repo fixed it on 2026-03-10 (commit 50b692c5, issue #25; our check, not from the paper).

7. **Unreproducible MIST (vDiffMS) checkpoint (Sec. 6.1.2).**
   - The released DiffMS MIST checkpoint, at least in batched mode, gives fingerprints "consistent with patterns of data leakage or contamination". The authors could not reproduce it from the documented recipe.
   - It was reused by MIST + MolForge and other de novo pipelines.
   - Table 4 (formula-known de novo, MIST + MolForge re-implemented):

| Setting | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan | MIST Tanimoto |
|---|---|---|---|---|---|---|---|
| MIST + MolForge† (corrected) | 10.73% | 22.15 | 0.37 | 14.48% | 17.88 | 0.41 | 0.457 |
| MIST + MolForge† (inflated, batch size=24) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 | 0.812 |

   - In the retrieval Table 3, the following rows are greyed (per the HTML colour styles) as relying on this checkpoint: "MIST vDiffMS" (46.42% hit@1), "DiffMS (generative retrieval)" (32.29%) and "MIST+MolForge (generative retrieval)†" (39.09%).
   - The appendix review guide states a different impact ("Tanimoto ... 0.37 to 0.52; de novo Top-1 inflates by ~17 pp; retrieval Top-1 inflates from 10.73% to 28.50%"), inconsistent with Table 4.
   - Independent corroboration (not from this paper): CoRe-Gen (arXiv 2605.12980, App. B, Table 7) reports that swapping only the encoder from an independently trained MIST to the released DiffMS MSG checkpoint raises its MSG top-1 / top-10 from 1.23% / 2.67% to 20.02% / 22.45%.

8. **Metric implementation divergence (Sec. 6.2, App. A.6-A.7).**
   - Pinned definitions:
     - InChIKey accuracy on the first 14 characters (connectivity) only.
     - Tanimoto on ECFP4 Morgan r=2, 2048 bits.
     - MCES via myopic-mces with threshold=15 and always_stronger_bound=True (stereo stripped).
     - Close match = RDKit-fingerprint (not Morgan) Tanimoto >= 0.675; meaningful match >= 0.40.
     - Report means with 99.9% bootstrap CIs (20,000 resamples, scipy.stats.bootstrap).
   - Table 10 (same DiffMS predictions, formula-known de novo; top-1 / top-10):

| Metric | Variant | Top-1 | Top-10 |
|---|---|---|---|
| Accuracy | InChIKey-14 (reference) | 0.0246 | 0.0443 |
| Accuracy | Full InChIKey | 0.0246 | 0.0443 |
| Tanimoto | Morgan r=2, 1024b | 0.2968 | 0.4034 |
| Tanimoto | Morgan r=2, 2048b (reference) | 0.2857 | 0.3925 |
| Tanimoto | Morgan r=2, 4096b | 0.2818 | 0.3892 |
| Tanimoto | Morgan r=3, 1024b | 0.2375 | 0.3266 |
| Tanimoto | Morgan r=3, 2048b | 0.2209 | 0.3102 |
| Tanimoto | Morgan r=3, 4096b | 0.2139 | 0.3036 |
| MCES | thld=100, bound=False | 21.21 | 16.51 |
| MCES | thld=15, bound=False | 15.87 | 14.24 |
| MCES | thld=15, bound=True (reference) | 16.02 | 14.39 |

   The full-InChIKey and 14-character accuracies are identical here, presumably because DiffMS outputs carry no stereo.

### Corrected de novo leaderboard (Appendix A.3, Table 9: MassSpecGym de novo, formula known "bonus")

| Model | Top-1 Acc | Top-1 MCES | Top-1 Tan | Top-10 Acc | Top-10 MCES | Top-10 Tan |
|---|---|---|---|---|---|---|
| MIST + MSNovelist | 0.00% | 39.84 | 0.06 | 0.00% | 18.83 | 0.15 |
| Spec2Mol | 0.00% | 36.78 | 0.12 | 0.00% | 36.02 | 0.16 |
| MIST + Neuraldecipher | 0.00% | 22.93 | 0.14 | 0.00% | 21.76 | 0.16 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| DiffMS | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 |
| FOAM (DiffMS + PubChem) | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 |
| MIST + MolForge† (corrected) | 10.73% | 22.15 | 0.37 | 14.48% | 17.88 | 0.41 |
| MIST + MolForge† (inflated, batch size=24; gray, invalid) | 31.75% | 12.30 | 0.68 | 40.55% | 9.80 | 0.74 |
| FRIGID | 18.29% | 13.49 | 0.43 | 22.00% | 11.65 | 0.47 |

Notes on Table 9:
- Best per metric: FRIGID for top-1 accuracy, top-1 Tanimoto and top-10 accuracy; FOAM for top-1 MCES, top-10 MCES and top-10 Tanimoto.
- The table does not say which rows were re-run versus copied. The MADGEN row equals MADGEN's own predicted-scaffold numbers. The DiffMS accuracy and Tanimoto equal the DiffMS paper, but its MCES (13.96 / 11.68) differs from the DiffMS paper (18.45 / 14.73) and from Table 10's reference MCES (16.02 / 14.39). Table 10's accuracy (2.46% / 4.43%) also differs from Table 9's 2.30% / 4.25%. These are internal inconsistencies that the paper does not explain.
- The MIST+MSNovelist, Spec2Mol and Neuraldecipher MCES values differ from those in DiffMS Table 1 (e.g. Neuraldecipher 22.93 vs 33.19), suggesting re-scoring with pinned MCES.
- The DiffMS, FOAM and MS-BART rows are not greyed even though DiffMS-family encoders use the vDiffMS checkpoint in other contexts. Wild greys only the retrieval uses of that checkpoint.
- Sample counts and ranking differ by method (e.g. DiffMS 100 samples by frequency, MolForge beam search). Wild imposes no common candidate budget.
- The "corrected" MolForge evaluation in A.1.2 excludes 474 spectra. Whether Table 4/9's corrected row uses the same subset is not stated.

### Corrected retrieval leaderboard (Table 3, formula-known retrieval; hit@1 / hit@5 / hit@20 / MCES@1; CIs omitted)

| Method | Hit@1 | Hit@5 | Hit@20 | MCES@1 | Status |
|---|---|---|---|---|---|
| Random | 3.06% | 11.35% | 27.74% | 13.87 | |
| DeepSets | 4.42% | 14.46% | 30.76% | 15.04 | |
| Fingerprint FFN | 5.09% | 14.69% | 31.97% | 14.94 | |
| DeepSets + Fourier | 6.56% | 16.46% | 33.46% | 14.14 | |
| MIST vMassSpecGym | 9.57% | 22.11% | 41.12% | 12.75 | |
| JESTR | 11.82% | 33.48% | 61.46% | 11.71 | |
| MVP | 13.96% | 36.88% | 68.12% | 10.36 | |
| FLARE | 22.66% | 50.00% | 75.15% | 9.00 | |
| Nearest Neighbor† | 9.58% | 22.26% | 39.92% | 13.82 | |
| MIST vDiffMS | 46.42% | 54.74% | 66.27% | 7.72 | gray |
| DiffMS (generative retrieval) | 32.29% | 54.36% | 75.47% | 6.67 | gray |
| MIST+MolForge (generative retrieval)† | 39.09% | 49.25% | 61.60% | 8.73 | gray |
| ICEBERG (forward model retrieval; imputed collision energies, App. A.5) | 36.18% | 60.70% | 78.83% | 6.61 | |
| MIST vFRIGID | 53.76% | 65.32% | 74.71% | 5.16 | not gray |
| FRIGID (generative retrieval) | 45.27% | 58.30% | 69.46% | 6.28 | not gray |
| (1) DreaMS + ChemBERTa (inflated / corrected) | 82.41% / 6.70% | 92.57% / 19.82% | 97.41% / 40.62% | 2.86 / 13.13 | inflated gray |
| (2) ChemFormer two-stage (inflated / corrected) | 63.89% / 7.60% | 70.52% / 19.12% | 75.86% / 39.31% | 5.39 / 13.23 | inflated gray |
| (3) ChemBERTa SMILES classifier (inflated / corrected) | 99.66% / 8.2% | 99.84% / 18.39% | 99.99% / 38.14% | 0.05 / 13.8 | inflated gray |
| (4) PubChem default ranking (spectrum-blind) | 49.98% | 54.13% | 61.04% | 7.43 | gray italics |
| (5) Ranking by number of chiral atoms (spectrum-blind) | 4.88% | 16.85% | 37.86% | 14.4 | gray italics |

The caption also mentions graying "models leaking a few test structures during training", but no other rows are styled gray in the HTML.

## Limitations and caveats

- Conceded (Sec. 7):
  - Covers only the first year of adoption (34 papers).
  - The leakage-gradient experiments illustrate trends, and the thresholds (e.g. Tanimoto 0.7) may shift with other models and corpora.
  - The ranking bias in retrieval candidate sets remains unresolved.
- Reader cautions:
  - Several internal inconsistencies: Table 9 vs Table 10 DiffMS accuracy and MCES; Table 4 vs the appendix review guide's inflation numbers; Table 3 PubChem prior (49.98%) vs the guide's ">90%".
  - Table 9 mixes reproduced and copied rows without marking which is which, and uses unequal sample budgets.
  - The decoder-leakage experiments use one decoder family (MolForge) and report no MCES.
  - The paper names neither the 17 flagged papers nor the per-paper verdicts. Only Fig. 1 categories are shown, as a figure.
  - Several authors (Coley, Wang, Manjrekar, Hassoun, Y. Wang) are authors of the audited DiffMS/FOAM/FRIGID/MADGEN, and FRIGID ends up the corrected leader.

## Relevance to CASMI

- Calibrates expectations. With the formula known, the best corrected de novo exact-match rates on MassSpecGym are FRIGID 18.29% top-1 / 22.00% top-10, MIST + MolForge about 10.7% / 14.5%, and DiffMS 2.3% / 4.3% (Table 9). Any paper claiming far more on MassSpecGym with a reused DiffMS MIST checkpoint should be distrusted.
- Directly applicable hygiene for our pipeline:
  - Fingerprint encoders must mask padding with -inf. Audit any MIST-derived code we use, including the subtle discarded-mask variant.
  - Any fingerprint → structure decoder or simulator we train must exclude our validation truths and their close analogs (Tanimoto >= 0.7), not just exact InChIKey matches. Otherwise our offline gains will not transfer to Kaggle.
  - Simulators used for augmentation (e.g. ICEBERG-style forward models) must not have seen validation molecules.
  - Our scoring already matches the pinned InChIKey-14 convention.
- Shortcut warning for our reranker: candidate-set priors (PubChem popularity, stereo annotation counts, SMILES formatting) can produce large spurious gains. Spectrum-blind PubChem order gives 49.98% hit@1 on formula-known MassSpecGym retrieval. Prior features may legitimately help on CASMI (whose truths are also "known" compounds), but ablating the spectrum (constant input) on our validation set would show how much of our reranker is spectral reasoning versus prior.
- Data: Wild's 2.5M data-safe decoder set contains HMDB and is forbidden for us. The 50M ZINC20 + UniChem set needs a provenance check before use. The v1.5 data-safe MIST-CF and ICEBERG are trained on the MassSpecGym training split. The MIST-CF fast filter is trained on formulas from the MassSpecGym pretraining molecule set, with test and validation formulas excluded (App. A.2.3). The paper does not detail the data-safe DreaMS training data. They are potentially usable (MIT repo), but check the MassSpecGym data provenance against our forbidden list first.

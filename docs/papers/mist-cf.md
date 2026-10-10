# MIST-CF: Chemical formula inference from tandem mass spectra

| | |
|---|---|
| Authors, venue, year | Goldman, Xin, Provenzano, Coley. J. Chem. Inf. Model. 64(7):2421–2431 (2024). Preprint arXiv:2307.08240 (v1, 17 Jul 2023) |
| Links | [arXiv 2307.08240](https://arxiv.org/abs/2307.08240) / DOI [10.1021/acs.jcim.3c01082](https://doi.org/10.1021/acs.jcim.3c01082) / code [samgoldman97/mist-cf](https://github.com/samgoldman97/mist-cf) (Zenodo 8151513 code, 8151490 data) |
| Full text | [full/mist-cf.md](full/mist-cf.md) (arXiv v1. The JCIM version was not fetched and may differ) |
| Task | Formula and adduct annotation, which is upstream of inverse retrieval |
| Input → output | MS1 precursor mass + MS/MS spectrum (+ instrument type) → ranked list of (precursor formula, adduct) candidates |

## Claim in one paragraph

MIST-CF frames de novo formula annotation as learning to rank with an energy-based model. Candidates are
(formula, adduct) pairs enumerated from the precursor mass. For each candidate, the MS2 peaks are
labelled with subformulae of that candidate. A MIST-style formula transformer scores the labelled set.
The model is trained with a softmax loss against decoy formulae. No fragmentation tree is built.

On held-out formulae of the public NPLIB1 set, top-1 is 0.741, rising to 0.769 when NIST20 is added to
training. The next-best neural baseline reaches about 0.64–0.65 (Table 1). MIST-CF's top-1 is 71% vs
48% for SIRIUS's formula module, scored on the combined formula and adduct composition (Fig. 5).

On the 304 positive-mode CASMI 2022 spectra, MIST-CF matches the manually curated winning SIRIUS
submission on joint formula and adduct accuracy, at 0.868 vs 0.868 (Table 2). It also makes a
prediction for every spectrum, where the submission covers 272.

## Method

- **Candidate generation** (§2.4). The SIRIUS mass-decomposition module enumerates formulae (SIRIUS
  5.6.3).
  - Element limits: C, H, N and O are unbounded; S ≤ 5, P ≤ 3, and each halogen ≤ 1. These recover
    96% of test formulae.
  - Filters: "COMMON" during training, "RDBE" at inference.
  - Tolerance: 10 ppm in training. At inference it depends on instrument: Ion Trap 15, Q-ToF 10,
    Orbitrap/FTICR 5 ppm.
  - Six positive adducts: [M+H]+, [M+Na]+, [M−H2O+H]+, [M+NH4]+, [M]+ and [M−2H2O+H]+.
  - The element set used for formula vectors has 18 entries: C, N, P, O, S, Si, I, H, Cl, F, Br, B, Se,
    Fe, Co, As, Na and K.
- **FastFilter** (§2.5). This is a feed-forward energy model on the formula alone, approximating
  p(F | M). It is trained on a large biomolecule formula database "extracted from various sources such
  as PubChem … prepared by Dührkop et al.", with all spectral-library formulae excluded. It keeps the
  top 256 candidates at inference and supplies hard decoys in training. The true formula is in its top
  256 99% of the time (Fig. 2c). Over 15% of spectra have more than 5,000 raw candidates (Fig. 2b).
- **Subformula assignment** (§2.3). This replaces SIRIUS with a small NumPy routine.
  1. Subtract the precursor adduct mass from all MS2 peaks, which assumes fragments carry the
     precursor's adduct.
  2. Enumerate all subformulae of the candidate with RDBE ≥ 0.
  3. Assign each peak its nearest subformula within 15 ppm.
  4. Keep the top N_p = 20 peaks by intensity (default).
- **Peak token features** (eq. 6), each an MLP input:
  - sinusoidal embedding of each element count of the subformula (periods are powers of 2 up to 256,
    then ReLU; 144+ dimensions);
  - the same embedding of the **loss formula** F − f(i), the formula difference to the precursor;
  - intensity;
  - ppm mass error (0 for the precursor token);
  - adduct one-hot;
  - instrument one-hot (Ion Trap, Q-ToF, Orbitrap, FTICR);
  - an is-precursor flag;
  - the number of annotated peaks.

  The precursor-candidate formula itself is token 0. The precursor's mass error is deliberately
  **not** given, because many training spectra carry a theoretical MS1 mass.
- **Scorer.** A transformer with MIST's featurized pairwise attention, read out at token 0 and passed
  through an MLP to a scalar energy G_θ.
- **Training.** Softmax cross-entropy of the true (F, A) against up to K = 32 FastFilter-selected
  decoys per spectrum (eq. 4). Adam optimizer, under 3 h on one RTX A5000. Hyperparameters: hidden 128,
  2 layers, dropout 0.1, learning rate 0.00045, batch size 4 (SI Table 1).
- **Inference.** Each candidate is scored independently, then all candidates are sorted. A
  user-supplied candidate list (e.g. from a database or BUDDY) can replace enumeration.

## Data

- **NPLIB1** (§2.6): the public GNPS set from CANOPUS, prepared as for MIST. It has positive-mode
  spectra of compounds under 1,500 Da: 10,709 spectra, 8,553 structures and 5,433 formulae.
  - Splits are **by chemical formula**: 10% of formulae, with all their spectra, form the test set.
    10% of the remainder is used for validation. There are 3 random formula splits.
- **NPLIB1 + NIST20**: the **commercial NIST20** library's Orbitrap high-resolution positive-mode
  spectra are added to training. Test-set formulae are excluded. The combined set has 45,838 spectra,
  30,950 structures and 15,315 formulae.
  - The test set is the same public NPLIB1 test set.
  - **Which runs use NIST20:**
    - Figure 3, the SIRIUS comparison (Fig. 5) and the N_p ablation (Fig. 4) use NPLIB1 + NIST20
      models.
    - Table 1 reports both training sets.
    - The CASMI 2022 section says "default MIST-CF model" without naming the training set. Treat it as
      likely NIST20-trained (unverified).
- **CASMI 2022.** 304 positive-mode spectra were extracted from the competition mzML files with MZmine
  3. 296 of the 304 formulae are recoverable under the element limits; iodixanol is one that is not.
  The MS1 tolerance is 5 ppm. The training data predate the competition announcement.
- **Forbidden-source flags.**
  - NIST20 is used in the main configuration.
  - FastFilter's formula database is "prepared by Dührkop et al." and is likely the same biomolecule
    collection that MIST describes as including KEGG, KNAPSAcK and **HMDB**. The paper does not list
    its sources, so this is unconfirmed.
  - The GNPS spectra themselves are fine for us.

## Results

**Table 1** (§3.2). Top-k accuracy of formula and adduct ranking on held-out NPLIB1 formulae, with up to
256 candidates per spectrum (COMMON filter plus FastFilter). Values are mean ± SEM over 3 formula
splits.

| Model | NPLIB1 top 1 | top 2 | top 3 | NPLIB1 + NIST20 top 1 | top 2 | top 3 |
|---|---|---|---|---|---|---|
| MS1 Only | 0.609 ± 0.002 | 0.773 ± 0.003 | 0.833 ± 0.003 | 0.623 ± 0.007 | 0.785 ± 0.008 | 0.847 ± 0.008 |
| FFN | 0.635 ± 0.009 | 0.786 ± 0.009 | 0.847 ± 0.007 | 0.652 ± 0.006 | 0.804 ± 0.009 | 0.867 ± 0.008 |
| Transformer (sinusoidal m/z) | 0.639 ± 0.006 | 0.791 ± 0.009 | 0.851 ± 0.006 | 0.626 ± 0.014 | 0.772 ± 0.008 | 0.840 ± 0.011 |
| MIST-CF | 0.741 ± 0.010 | 0.878 ± 0.009 | 0.919 ± 0.007 | 0.769 ± 0.006 | 0.897 ± 0.007 | 0.931 ± 0.005 |

**Peak-count ablation** (§3.2, Fig. 4). One split, NPLIB1 + NIST20. Top-1 accuracy is 0.673, 0.729,
0.754, 0.756 and 0.774 for at most 1, 5, 10, 20 and 50 subformula peaks. Zero peaks corresponds to MS1
Only at 0.623.

Note that the text also says the score rises "from 0.662 to 0.720 for 1 and 2 spectrum peaks", which
contradicts the 0.673 it gives for 1 peak. Both statements are copied as written.

**vs SIRIUS formula module** (§3.3, Fig. 5). NPLIB1 test set, models trained on NIST20 + NPLIB1.
Accuracy is scored on the summed formula + adduct composition. MIST-CF takes candidates within 10 ppm
and keeps 256 after FastFilter. SIRIUS has 300 s tree and compound timeouts.

- **Accuracy:** top-1 is 71% for MIST-CF vs 48% for SIRIUS.
- **Coverage:** SIRIUS fails on 10.77% of spectra. Failures average 700.80 Da vs 378.06 Da for
  successes.
- **Disagreements:** SIRIUS is right where MIST-CF is wrong on about 3% of spectra. The reverse holds
  on 36%.
- **Wall time** (SI S2), 10 spectra under 700 Da on 1 core: MIST-CF takes 39.31 ± 0.49 s and SIRIUS
  takes 112.61 ± 0.21 s with a 1-minute timeout.

**Table 2** (§3.4). CASMI 2022 positive mode. Top-1 accuracy is divided by all 304 spectra, not by the
number predicted.

| Method | Accuracy (F) | Accuracy (A) | Accuracy (F + A) | Predicted |
|---|---|---|---|---|
| SIRIUS version 5.6.3 | - | - | 0.641 | 274 |
| SIRIUS version 5.6.3 (CSI:FingerID) | 0.516 | 0.543 | 0.678 | 254 |
| SIRIUS (Submission) | 0.865 | 0.855 | 0.868 | 272 |
| MIST-CF (50 peaks) | 0.842 | 0.901 | 0.862 | 304 |
| MIST-CF (20 peaks) | 0.822 | 0.885 | 0.868 | 304 |

How the rows differ:

- "SIRIUS (Submission)" is the CASMI 2022 entry by the SIRIUS authors. It used ion identity molecular
  networking and manual curation. On its own 272 submitted spectra it scores higher than MIST-CF.
- "SIRIUS (CSI:FingerID)" re-ranks formulae by structure-database (PubChem) score.

**Comparison with BUDDY.** None was done. The authors say BUDDY's database-dependent candidate space
"limits our ability to perform a direct comparison". The authors also report no numbers on MassSpecGym.

## Limitations and caveats

- **Scope.** Positive mode only. There is no MS1 isotope score, no adduct switching in fragments, and
  candidate enumeration still relies on SIRIUS's decomposer (§4).
- **Rare adducts.** Accuracy falls on rare adducts such as K+ and with increasing mass (Fig. 3d,e).
  Those values are figure-only and not transcribed.
- **Optimistic in-domain test.** The NPLIB1 test comes from the same GNPS distribution as training.
  Formula splits prevent formula overlap but not class overlap.
- **CASMI 2022 caveats.** The evaluation is retrospective, but on data released after training-set
  construction. The 0.868 "tie" uses the denominator of all 304 spectra, which favours a method that
  always predicts.
- **Training-set ambiguity.** It is unclear whether the CASMI and SIRIUS-comparison models used NIST20.
  The SIRIUS comparison did.
- **FastFilter as a prior.** FastFilter is a learned prior over biomolecule formulae. On unusual
  natural-product formulae it could drop the truth before the transformer sees it. Recall is 99% at
  256 on their data.
- **Version.** Only arXiv v1 was read, and the JCIM version may report different numbers.

## Relevance to CASMI

- **The formula problem is mostly given.** In CASMI the formula is effectively known, so MIST-CF's
  headline task is mostly solved for us. However, our candidate retrieval pulls structures within
  10 ppm, and "multiple formulas can survive" ([data_model](../data_model.md)). A MIST-CF-style
  (formula, adduct) energy is a cheap candidate-level feature for down-weighting wrong-formula
  candidates before structure scoring. It is also a check on the assumed adduct. Our graph scoring
  *requires* known adducts, and MIST-CF reached 0.885–0.901 adduct accuracy on CASMI 2022.
- **Cross-head features to borrow.** Its peak-token features are a near-direct recipe for our cross
  head's formula-annotation inputs:
  - sinusoidal element-count embedding of the fragment formula **and** of its complement loss F − f;
  - signed ppm error per peak;
  - is-precursor token and annotated-peak count;
  - instrument one-hot.

  We already feed match codes, ambiguity and error. The **complement-formula embedding** and
  **count-level sinusoidal encoding** are the parts we may lack. The precursor-token readout and the
  2-layer, hidden-128 size show this signal does not need a large model.
- **Training recipe.** Softmax against hard decoys chosen by a cheap prior (FastFilter, K = 32) mirrors
  our cross CE over 15 same-formula decoys. MIST-CF's result that hard, prior-selected negatives
  suffice supports raising our decoy count or selecting decoys by a cheap similarity prior.
- **Peak count.** The N_p ablation shows accuracy saturating near 20 peaks for formula ranking, rising
  only 0.756 → 0.774 at 50. Our cross head uses the strongest 64. For structure discrimination among
  same-formula isomers, minor peaks may matter more than for formula ranking, so this argues for no
  change.
- **Data rules.** Do not reuse their pretrained checkpoints or FastFilter as-is: NIST20 is in the
  training data, and the FastFilter database may contain HMDB. A retrain on GNPS + MoNA + MassBank and
  COCONUT/LOTUS/PubChem formulae would be allowed.

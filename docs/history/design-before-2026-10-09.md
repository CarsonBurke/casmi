> Historical document preserved on 2026-10-09 before the documentation reorganization.
> Claims, estimates and plans describe its original scope; they are not current conclusions.
> Relative links have been adjusted for this archive directory.

# Design

For a code-grounded map of the current data types and model interfaces, see
[Observations, candidate space, and models](../data_model.md). This document also includes design intent.

## Objective

MRR@25 over ~400 hidden molecules, each with 1–16 timsTOF MS/MS spectra, matched on the
tautomer-canonical InChIKey14 (connectivity only). Test molecules belong to three hidden classes:

| class | definition | what reaches it |
|---|---|---|
| 1 | structure has public reference spectra | library search + any structure scorer |
| 2 | structure in PubChem or COCONUT, no public spectra | database retrieval + structure scorer |
| 3 | structure in neither | generation + structure scorer |

Class 1 is pinned by a public probe: a library-only submission scored 0.151 on the public LB with a
simulated class-1 MRR of ~0.93, so class 1 is ~16 %. The 45 / 39 split of the rest is a forum
estimate and unconfirmed (one public decomposition argues class 3 is nearer 55 %). See "Hidden test
and leaderboard" below.

## Framing

For a molecule with spectra `S`, rank candidate structures by the posterior

    log P(M | S) = log P(S | M) + log P(M) + const

over a candidate universe `U = library structures ∪ PubChem ∪ COCONUT ∪ generated structures`.

* `P(S | M)` is estimated by a **fragment-grounded forward model**: a molecule encoder predicts a
  distribution over the ions of `M`'s combinatorial bond-cleavage fragments; the observed spectrum is
  scored under that distribution. A forward likelihood is directly comparable across same-formula
  isomers, which is where nearly all of the residual error lives (forum measurements: same-formula
  isomers account for ~95 % of the class-2 gap with a COCONUT-sized pool).
* Complementary evidence that the forward model does not see is combined in a final learned ranker:
  library spectral similarity (class 1), spectral-analog structural similarity, an inverse
  (spectrum → embedding) model score, and structure priors (database membership, natural-product
  likeness, literature/patent counts).
* Class-3 candidates come from generation (analog editing toward the exact formula, and a learned
  generator), scored by the same model so that probabilities stay comparable.

The final ranker must be trained on queries whose candidate lists look like the test's: held-out
structures, timsTOF spectra wherever possible, and a realistic class mix.

## Evaluation (built before any model)

All dev models are trained with an InChIKey14-wide (metric-key-wide) holdout. Held-out molecules
come from three query pools:

* `np`  – the 250 `enveda-np-examples` structures, queried with their timsTOF spectra (same
  instrument and pipeline as the test).
* `e180` – `enveda-180` structures, queried with their timsTOF spectra. They are synthetic,
  drug-like vendor compounds far from natural products (median nearest COCONUT/LOTUS Tanimoto
  0.39), so they are a stress test, not part of the headline.
* `pub` – natural-product structures from the other libraries, queried with their spectra
  (not timsTOF; more statistical power, instrument-mismatched).

Each held-out molecule is assigned a simulated class:

* C1: the query spectra are removed, but the structure's other spectra stay in training and in the
  reference library.
* C2: every spectrum of the structure is removed from training and the library; the structure stays
  in the candidate databases.
* C3: additionally removed from every candidate database (by metric key).

Headline metric: class-mix-weighted MRR@25, averaged over the `np` and `pub` pools, reported per class
and pool, scored with the official metric's canonicalisation.

## Pipeline

1. corpus: cleaned spectra, parsed adducts and collision energies, instrument domains, one row per
   structure with its metric key.
2. candidate DB: PubChem ∪ COCONUT ∪ LOTUS ∪ training structures, indexed by monoisotopic mass, with
   prior features.
3. fragment enumerator (numba): connected atom subsets reachable by ≤ k bond cuts.
4. forward model: graph encoder → per-fragment ion logits (H shifts × ion types) + noise bin;
   trained by spectrum likelihood, then discriminatively against same-formula decoys.
5. inverse model: spectrum encoder ↔ molecule encoder, contrastive with hard negatives.
6. library / analog search.
7. generation for class 3.
8. ranker + slot allocation across candidate sources.

## Hidden test and leaderboard (studies)

* **The visible `test.parquet` is a placeholder.** All 1,213 spectra are verbatim `enveda-180`
  training spectra, and each of the 400 molecules maps to exactly one training structure
  (`casmi.studies.class_mix`: best library similarity 1.0 for every query). A lookup would score ~1.0,
  but the public LB top is ~0.47. The hidden test (~400 molecules, with matching
  `sample_submission.csv`) is swapped in when the notebook is rerun for scoring. Test-set statistics
  therefore say nothing about the hidden class mix, and the submission notebook must run the full
  pipeline on whatever it is given. Commit runs see only the placeholder.
* **Rerun environment** (from public notebooks):
  * internet off; GPU (T4) allowed; 9 h limit;
  * attached datasets carry the candidate DBs and weights (public entries attach a ~106M-row PubChem
    mass table);
  * the public LB covers roughly 130 molecules.
* **LB noise.** With ~130 public molecules, one submission's MRR has a sampling sd of ~0.04
  (simulated for a 0.40-MRR system), versus ~0.027 for the ~270 private molecules. Public-LB
  differences under ~0.03 between unrelated systems are not evidence. Paired differences of closely
  related submissions are less noisy; public notebooks report ±0.007 between reruns of identical
  code.
* **Public reference points:**
  * library-only 0.151;
  * analog propagation and a learned ranker 0.23–0.34;
  * the forward models ICEBERG/GLACIER fused with a fingerprint net and a popularity prior 0.40;
  * a PubChem-only probe (keys outside train ∪ COCONUT) 0.037;
  * adding PubChem top-50 isomers *without* discriminative scoring dropped one system from 0.335
    to 0.205.

  No public notebook does serious class-3 generation; one uses ~45 one- or two-step biosynthetic
  transforms of analog parents.
* **Class-3 recall depends on novelty** (`casmi.studies.c3_realism`). Generation recall by the
  truth's nearest-seed Tanimoto (Morgan r2, COCONUT ∪ LOTUS, truth excluded):

  | nearest-seed Tanimoto | < 0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | ≥ 0.9 |
  |---|---|---|---|---|---|---|
  | `pub` recall | 0.20 | 0.31 | 0.53 | 0.72 | 0.80 | 0.86 |
  | `np` recall | 0.25 (n=4) | 0.00 (n=3) | 0.83 | 0.96 | 0.94 | 1.00 |

  * The `np` pool's C3 truths are close to known natural products (median 0.81), because they are
    known structures removed from the DB and their relatives stay. Truly novel test molecules can be
    farther away, so the `np` C3 recall (0.90) is an upper bound. The `pub` curve is the better guide
    for more novel targets.
  * About a fifth of high-similarity misses have the seed's exact formula: positional isomers
    (acyl position on a sugar, aromatic substitution position) and E/Z variants. These are edit
    types the generator lacks.

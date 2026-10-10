# FOAM: Generative structural elucidation from mass spectra as an iterative optimization problem

| | |
|---|---|
| Authors, venue, year | Mrunali Manjrekar, Runzhong Wang, Samuel Goldman, Jenna C. Fromer, Connor W. Coley (MIT); arXiv preprint, 7 Feb 2026 (v1, latest as of 2026-10-09); no venue stated |
| Links | arXiv 2602.07709 (https://arxiv.org/abs/2602.07709); code https://github.com/coleygroup/foam (MIT license); MassSpecGym ICEBERG weights and PubChem/DiffMS seed caches on Zenodo doi:10.5281/zenodo.18502041; NIST'20 ICEBERG weights not public |
| Full text | [full/foam.md](full/foam.md) |
| Task | de novo generation by iterative optimization (genetic algorithm + forward spectrum simulator as oracle); also a reranker/refiner of seeds from other tools |
| Input → output | MS/MS spectrum (+ adduct, collision energies, instrument) + known molecular formula + seed structures with that formula → candidate structures ranked by ICEBERG-predicted spectral entropy similarity |

## Claim in one paragraph

FOAM treats structure elucidation as molecular optimization. Starting from seed molecules that share the query's formula (all PubChem formula matches, optionally plus outputs of an inverse model such as DiffMS), it runs an NSGA-II multi-objective graph genetic algorithm whose crossover and mutation operators preserve the molecular formula exactly. Each candidate is scored by simulating its spectrum with ICEBERG and computing entropy similarity to the query (objective 1) plus a normalized SAScore (objective 2). On the NIST'20 random-split test set (4,925 instances; true structure removed from the seeds) FOAM encounters the true structure in 68.1% of searches and, after 3 generations, ranks it top-1 in 11% and top-10 in 31% (Figure 2; Sec. "FOAM successfully optimizes..."). Seeded with 100 DiffMS samples plus PubChem on MassSpecGym, it raises top-10 exact match from 4.25% (DiffMS) to 10.28%, while top-1 drops from 2.30% to 1.50% (Table 1). Bottleneck by the authors' own analysis: the oracle (ICEBERG accuracy), not search; the GA finds "decoys" with higher predicted similarity than the truth in 95.2% of searches.

## Method

Loop (Figure 1b; Methods):
1. Seeds: molecules with exactly the query formula. Deduplicated, stereo removed. NIST'20 experiments: all PubChem (Jan 2024 cache; salts, fragmented structures and >1,500 Da removed; deduplicated across tautomers and stereoisomers, Sec. S1.1) formula matches, true molecule excluded by first-layer InChI match. MassSpecGym: PubChem matches (truth excluded) plus up to 100 DiffMS samples per spectrum, filtered to exact formula match (DiffMS only fixes heavy atoms), truth kept if DiffMS produced it. At least one seed is required. Seed scoring does not count toward the call budget.
2. Simulation: ICEBERG predicts a spectrum per candidate at the query's adduct and each collision energy.
3. Score: entropy similarity, specsim(T, s) = 1 - (2 H(0.5(T+s)) - H(T) - H(s)) / ln 4, computed per collision energy and averaged with weights 4 (spectrum has >=5 peaks), 1 (1-4 peaks), 0 (no peaks). All scores cached in a buffer.
4. Selection: NSGA-II. Objectives = spectral similarity and S = (10 - SAScore)/9 (RDKit SAScore). Non-dominated sorting into Pareto fronts, crowding distance within a front, top 200 form the population/mating pool. A weighted scalarized single objective "tended to perform worse" (no number given). Binary tournament mating selection.
5. Offspring: 600 attempts per generation. Formula-constrained crossover (adapted from GraphGA as implemented in PMO): pick a bond order (single/double/triple) at random, break all bonds of that order in both parents, find fragment pairs with identical subformula but different connectivity, swap, take one of the two products at random; ring and non-ring variants (Fig. S1). Up to 10 crossover attempts. Then mutation with probability 0.20, choosing one of 7 formula-preserving operators (Table S1): bond order upgrade+downgrade 0.14; bond order downgrade + ring formation 0.07; bond order upgrade + ring break 0.07; ring formation + ring break 0.16; cut-and-paste swaps (move a single-bonded group by swapping with an H) 0.28; heteroatom migration around a ring 0.14; ring fusion 0.14. Ring operators get probability 0 (renormalized) when the molecule has no rings / no neighboring rings. With fewer than 5 seeds, crossover is paused and multiple mutations are used instead. Duplicates, RDKit-invalid products and failed crossovers are dropped, so fewer than 600 new molecules per generation.
6. Truncation: once 20% of the population exceeds 0.4 similarity, remove all molecules at or below 0.35.
7. Termination: options are max oracle calls, max generations, or a similarity cutoff. Used: max calls, 7,500 for NIST'20; for MassSpecGym the Methods and Table S1.7 say 1,500 calls, while the Results text says 5,000 (internal inconsistency; Table 1 text says "one generation of FOAM"). Calls are counted per molecule, not per collision energy.
8. Output: candidates sorted by spectral similarity only (SAScore is used for selection, not for the final ranking).

Confidence model: logistic regression (L1, C=1, balanced classes) on adduct one-hot, number of collision energies, best candidate's similarity and SAScore, generation count, number of seeds; predicts top-10 exact match at end of trajectory, 5-fold CV mean AUROC 0.841 (Figure 3d; Methods).

ICEBERG for MassSpecGym: modified to take an instrument parameter; 47% of MassSpecGym spectra lack collision energy, which they imputed with the NIST'20-trained ICEBERG by sweeping 0-150 eV and taking the energy with the lowest entropy distance (2.5 million fragmentations, about two weeks on 3 A5000 GPUs), then trained ICEBERG-Generate and ICEBERG-Score (cosine loss) on the MassSpecGym train split (Sec. S1.4.2).

## Data

- NIST'20 (forbidden for us): ICEBERG trained on the random (seed=1, 2D-InChIKey-disjoint) split, 429,751 training spectra / 20,676 molecules; test 53,074 spectra / 2,556 molecules, grouped into 4,925 test instances (molecule x adduct, collision energies merged; 1-29 spectra per instance); Orbitrap only; 10 adducts (Table S2, [M+H]+ 214,331 training spectra down to [M+K]+ 622). All headline NIST numbers are on this set.
- MassSpecGym: 231,104 spectra, official MCES split, [M+H]+ and [M+Na]+ only, Orbitrap and QToF. Each collision energy is a separate test instance: 17,082 test instances, minus 65 with elements DiffMS cannot handle (Sec. S1.4.2).
- PubChem (Jan 2024) as seed library.
- NIST taint for us: the released MassSpecGym ICEBERG checkpoint was trained with collision-energy pseudo-labels produced by the NIST'20-trained ICEBERG. The authors call the leakage concern "minimal", but for our rules this checkpoint is derived from a NIST-trained model and should be treated as unusable as-is. The NIST'20 ICEBERG weights are of course forbidden.
- DiffMS seeds: DiffMS's decoder pretraining corpus includes HMDB (see the DiffMS entry); DiffMS-seeded results inherit that.

## Results

NIST'20 random split, 4,925 test instances, formula known, true structure removed from PubChem seeds, population 200, 600 offspring/gen, up to 7,500 ICEBERG calls (numbers from Results text; curves only in Figure 2):
- Top-10 mean predicted spectral similarity rises by 0.09 over the search (Fig. 2a).
- Encounter rate (truth generated at any rank): 68.1% at end of search; 50.6% of the found ones are found within the first 3 generations (Fig. 2b). 31.9% never found.
- 95.2% of searches see at least one decoy (similarity >= truth's predicted similarity); i.e. only 4.8% have none at the end (Fig. S2a).
- Tanimoto (Morgan r2, 2048) of the best of the top-10 to the truth: 0.62 after 2 generations vs 0.52 at generation 0 (= ranking the PubChem seeds by ICEBERG, i.e. plain ICEBERG retrieval with the truth removed) (Fig. 2c). Discussion quotes 0.63.
- Exact match (2D InChIKey first block) after 3 generations: top-1 11%, top-10 31% (Fig. 2d). Top-1/top-10 structural similarity peaks at generation 2-3 and then decays as decoys accumulate; exact-match ranks stay roughly stable, "worsening only slightly". At the end of the trajectory (7,500 calls) about 28% have the truth in the top 10 (Methods, confidence model).

Seed relevance and oracle accuracy (NIST'20, after 3 generations, Figure 3):
- Top-10 exact match is 8.1% when the closest seed has Tanimoto 0.2-0.4 to the truth and 31.5% when it is 0.4-0.6 (Fig. 3b; Results text). Other bins are only in the figure.
- When ICEBERG's predicted spectrum for the true molecule has similarity >= 0.8 to the experimental spectrum, top-10 exact match reaches 53.4% (Fig. 3c).
- After 25 generations only ICEBERG accuracy correlates strongly with outcome (Fig. S5, figure only).
- Worked example (Fig. 4): an angular furanocoumarin found and ranked first in generation 4, starting from a top seed with the same scaffold; rank-2 was the linear furanocoumarin isomer. A prostaglandin ([M-H+H2O]- adduct, rare in training) found in generation 6 but ranked 28th behind decoys.

MassSpecGym (Table 1; test split as in DiffMS with 65 instances dropped; formula known; seeds = up to 100 DiffMS samples (formula-filtered, truth retained) + PubChem formula matches (truth removed); ICEBERG retrained on MassSpecGym train; budget 1,500 calls per Methods, 5,000 per Results text; ranked by predicted similarity; "Unless otherwise noted, all metrics are reproduced from corresponding works"; ‡ = MCES recalculated; * = internal reimplementation; myopic MCES threshold 15; Tanimoto Morgan 2048 r2; top-10 = best of 10). Methods whose leakage-freeness could not be confirmed (MIST+MolForge, Gaia-01, TTT) were excluded.

| Model | Top-1 Acc. | Top-1 MCES | Top-1 Tani. | Top-10 Acc. | Top-10 MCES | Top-10 Tani. |
|---|---|---|---|---|---|---|
| MIST + MSNovelist *‡ | 0.00% | 39.84 | 0.06 | 0.00% | 18.83 | 0.15 |
| MIST + Neuraldecipher *‡ | 0.00% | 22.93 | 0.14 | 0.00% | 21.76 | 0.16 |
| Random Generation | 0.00% | 21.11 | 0.08 | 0.00% | 18.26 | 0.11 |
| MS-BART | 1.07% | 16.47 | 0.23 | 1.11% | 15.12 | 0.28 |
| MADGEN | 1.31% | 27.47 | 0.20 | 1.54% | 16.84 | 0.26 |
| OMG (ESP) | 2.42% | 55.43 | 0.13 | 5.53% | 54.21 | 0.18 |
| DiffMS ‡ | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 |
| FOAM (DiffMS + PubChem) | 1.50% | 12.21 | 0.35 | 10.28% | 6.06 | 0.53 |

Note DiffMS MCES here (13.96 / 11.68, recalculated) differs from the 18.45 / 14.73 that DiffMS-derived tables in CoRe-Gen and DualLGD quote.

Further MassSpecGym numbers (Results text; Sec. S1.9): FOAM encounters the truth in 33% of searches after one generation vs 5.8% where the DiffMS seeds already contained it. Mean predicted similarity of the true molecule: 0.193 for MassSpecGym spectra with missing collision energy, 0.427 with known collision energy, 0.648 on NIST'20; top-10 exact match 4.7% (missing CE) vs 14.0% (known CE) (Extended Data Fig. 1d).

Compute (Sec. S1.5): NIST'20, 3 generations (about 800 calls) takes 4 min per instance, full 7,500 calls about 20 min on average, on 72-core CPU nodes dispatching ICEBERG to separate GPU nodes (H200/H100/2080Ti). MassSpecGym full search (1,500 calls) about 3 min on average. Reference: ICEBERG scores 500 molecules x 3 collision energies in 30 s on one H100. Settings: ICEBERG batch 32, 8 ICEBERG workers per 32 GB GPU (Tables S1.6/S1.7). Generating DiffMS seeds for all of MassSpecGym took about one week on 6 H100s.

## Limitations and caveats

- Oracle-limited: the GA exploits ICEBERG errors; structural similarity of the top picks peaks at generation 2-3 and decays; 95.2% of searches find decoys. Longer search mainly helps encounter rate, not ranking.
- Top-1 gets worse when seeding from DiffMS on MassSpecGym (2.30% to 1.50%); the gain is in top-10 and in near-misses.
- Headline NIST'20 numbers use a random (not scaffold/MCES) split with NIST spectra (many collision energies per instance, up to 29), a much richer input than ours, and ICEBERG trained on NIST'20.
- Seeds come from PubChem with only the exact truth removed: close analogs/isomers of the truth stay in the seed set, which (per Fig. 3b) is what drives success. This matches a "known-chemistry neighbourhood" setting, not discovery of novel scaffolds.
- MassSpecGym call budget stated inconsistently (1,500 vs 5,000) and "one generation" wording in Table 1 text.
- Exact-match metric is the 2D InChIKey first block (stereo ignored), same as ours; MassSpecGym table mixes reproduced and copied numbers.
- MassSpecGym ICEBERG uses NIST-derived collision-energy pseudo-labels; MassSpecGym-in-the-Wild style transitive-leakage concerns are not addressed beyond the authors' statement.
- No result with predicted formulas; formula assumed exactly known.

## Relevance to CASMI

This is the closest published analogue to what we would build: formula-preserving analog generation around retrieved candidates, reranked by forward-simulated spectral similarity.

- Our setting matches its assumptions. The formula is effectively known (98-100% top-1). FOAM's strongest lever, a seed within Tanimoto 0.4-0.6 of the truth (top-10 exact match 31.5% vs 8.1% for 0.2-0.4 on NIST'20, Fig. 3b), is what our retrieval already supplies: for the pub C3 truths missing from our pool, the median nearest top-20 candidate has Tanimoto 0.64 (ABLATIONS.md, "Repair reach"), so most of those sit at or above FOAM's good bin. Seed with our top-k retrieved candidates instead of all PubChem formula matches.
- Expected effect: the paper predicts a gain at top-10 (MassSpecGym 4.25% to 10.28%) but possibly a loss at top-1 (2.30% to 1.50%) when FOAM output replaces the seed ranking. MRR@25 is dominated by the top ranks, so do not let GA products displace retrieved candidates wholesale. Merge them into our pool and rerank with our existing forward and inverse scorer plus retrieval priors. Cap the number of injected analogs, and use few generations: the paper's best ranking is at 2-3 generations.
- Oracle: FOAM's ICEBERG checkpoints are unusable for us (NIST'20 weights; the MassSpecGym checkpoint depends on NIST-derived collision-energy labels). Plug in our own forward model as the oracle. The paper's finding that the oracle is the bottleneck implies our forward scorer's accuracy will bound the gains. Expect decoys, and prefer an ensemble of our forward and inverse scores over forward similarity alone.
- Directly adoptable pieces (MIT code): the formula-preserving crossover and mutation operators (Table S1 probabilities), the NSGA-II plus SAScore regularizer, the similarity-truncation rule, collision-energy weighting by peak count, and the logistic-regression confidence features.
- T4 budget: their per-query costs are 3-20 min with large CPU nodes and H100-class GPUs, far too slow for a Kaggle T4 at full settings. A budget version (seeds = our top-20, 1-3 generations, a few hundred offspring) is the realistic variant, and its cost depends on our forward model's throughput. No T4 timings are reported.
- The "decoy" phenomenon and the NP-like structure of our queries (glycosides, regio-isomers) suggest the GA will produce many near-isomers with indistinguishable predicted spectra. Most of the benefit will show in top-10/top-25 coverage, which still helps MRR@25 a little.

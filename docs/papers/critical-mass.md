# Critical Mass: structure-disjoint splits drift with the libraries they are built on

| | |
|---|---|
| Authors, venue, year | Tomo Oga, Devesh Shah, Cailum M. K. Stienstra, Gabriel Asher, Antonio H. de O. Fonseca, Niall O'Connor, Michael Widrich (Matterworks, Inc.). arXiv preprint, 8 Oct 2026 (v1, only version as of 2026-11-19). A short version is a NeurIPS 2026 ICBINB-BIO workshop poster ("Critical Mass: A Fixed Threshold is Not a Fixed Benchmark", OpenReview fp32tXFEAo). |
| Links | arXiv 2610.12694 (https://arxiv.org/abs/2610.12694). No code link in the paper. |
| Full text | [full/critical-mass.md](full/critical-mass.md) |
| Task | Benchmark methodology: MCES-threshold structure-disjoint splits at large library size |
| Input → output | Structure library → single-linkage MCES-10 partition; held-out size and mass bias |

## Claim in one paragraph

MassSpecGym's out-of-distribution split clusters structures by single linkage under myopic MCES and requires
every test structure to be at MCES > 10 from every training one. That rule was set on about 29k structures.
Public MS/MS libraries now hold 227,690 unique structures: SpectraVerse 1.0.1 (44,240) plus Enveda-180
(183,476), overlapping in only 26 structures. The authors make the exact split feasible at that size. Admissible
vectorised lower bounds plus a union-find skip, which never solves a pair whose endpoints are already connected,
cut 2.6e10 pairs to 1.15e7 integer programs, 2,259× fewer, with a provably identical partition. 3,813
core-hours replace an estimated 58,901. At this scale the near graph percolates. One component holds 95.5 % of
the union, so no more than 4.5 % can be held out (0.84 % for Enveda-180 alone). What remains is heavier: a
held-out compound outweighs a training one with probability 0.881 (union) or 0.836 (Enveda-180). An absolute
budget of 10 edits is a loose tolerance for small molecules and a tight one for large ones, so large molecules
are the ones that fail to connect. MCES-10 benchmarks on large libraries therefore confound structural
novelty with extrapolation to larger molecules.

## Method

- **Distance.** Myopic MCES (Kretschmer et al.): the minimum over element-preserving partial atom maps of the
  weight of unpaired bonds plus |w_A − w_B| for paired bonds. Bond weights are 1, 1.5 (aromatic), 2 and 3.
- **Bounds** (App. A.2, all admissible lower bounds, checked exhaustively against MassSpecGym's published
  matrix):
  - |W(A) − W(B)|, total bond weight, evaluated as a range query over sorted W;
  - L1 imbalance of per-element-pair bond-weight classes;
  - filter1, per-element sorted weighted-degree sequences;
  - filter2, neighbourhood matching, applied per pair before the integer program.
- **Union-find skip** (Kruskal cycle rule). Candidates are bucketed by bound and solved cheapest first. A pair
  whose endpoints already share a proven-near component cannot change the partition, so it is skipped. This
  removes 97.8 % of candidates.
- **Solver.** HiGHS, 5 s budget, presolve off (presolve wrongly reports infeasible on near pairs). A timeout is
  counted as near, on the leakage-safe side. The interval between counting timeouts near and counting them far
  is ≤ 0.58 pp of giant size at every rung.
- **Validation.** On MassSpecGym's 34,731 structures, resolving bridging timeouts reproduces its published
  partition exactly: 7,770 clusters, giant 22,768.
- **Experiment.** Random subsamples of 10k–160k structures plus the full libraries, for the union and for
  Enveda-180 alone, each split at T = 10. Metrics:
  - achievable holdout 1 − g/N, where g is the giant component size;
  - mass AUC: the probability that a non-giant compound is heavier than a giant one.
  - App. E repeats the full union at T = 5. App. F swaps Enveda-180 for 183,450 COCONUT structures (< 1000 Da).
- **Standardisation.** SpectraVerse's pipeline: desalt, strip stereo, neutralise, canonicalise tautomers.

## Data

- SpectraVerse 1.0.1 (Zenodo 10.5281/zenodo.17252773) and Enveda-180 (Zenodo 10.5281/zenodo.21346580). Only the
  SMILES fields are read. Enveda-180 is allowed for us. We have not checked SpectraVerse's source mix.
- COCONUT 09-2024 (App. F): allowed.
- No spectra or models are trained. There is no NIST or proprietary input.

## Results

Main text and Fig. 2; T = 10; full libraries:

| Library | N | Giant component | Achievable holdout | Mass AUC (holdout heavier) |
|---|---|---|---|---|
| SpectraVerse + Enveda-180 (union) | 227,690 | 95.5 % | 4.50 % | 0.881 |
| Enveda-180 alone | 183,476 | – | 0.84 % | 0.836 |

- Fig. 2 (read from the figure):
  - Union achievable holdout falls from about 33 % at N = 10^4 to about 5.5 % at 1.6e5.
  - Enveda-180 falls from about 29 % to about 1 %.
  - Mass AUC rises from about 0.69 at N = 10^4 to 0.87 (union) and 0.82 (Enveda-180) at 1.6e5.
- With every timeout counted far (the leaky end, Table 4), the union giant still climbs monotonically from
  63.02 % (N = 10k) to 95.33 % (full).
- Enveda-180 is narrow in mass (IQR 44 Da). Its median mass is 329.2 Da in training against 384.3 Da in the
  holdout.

Threshold (App. E.1, full union):

| | T = 10 | T = 5 |
|---|---|---|
| clusters | 7,092 | 85,602 |
| giant | 95.50 % | 26.54 % |
| achievable holdout | 4.50 % | 73.46 % |
| mass holdout AUC | 0.881 | 0.637 |
| holdout median max ECFP4 Tanimoto to train | 0.427 | 0.566 (random split: 0.648) |
| holdout share with a train neighbour at Tanimoto > 0.7 | 4.1 % | 8.7 % (random: 34.9 %) |
| holdout fingerprint-identical to a train compound | 0.254 % (26) | 0.154 % (70) |

- At T = 5 an 80/10/10 split exists (182,152 / 22,769 / 22,769). Median mass is 331.2 Da in train against
  343.1 Da in holdout.

COCONUT counterfactual (App. F, Fig. 8):
- Natural products percolate more slowly. Achievable holdout falls from 40.6 % to 14.6 % (at N = 160k).
- Mass AUC rises from 0.647 to 0.726.
- At N = 160k the giant's median mass is 393.1 Da against 538.4 Da outside it.

Fingerprint–MCES disagreement (App. E.2, on MassSpecGym's matrix):
- 2,853 pairs over 953 structures (129 families) have ECFP4 Tanimoto ≥ 0.999 yet MCES ≥ 10. 43.5 % differ by a
  multiple of CH2, e.g. C14 against C25 fatty acids, and tetra- against octa-ethylene glycol.
- A further 3,599 pairs have Tanimoto between 0.9 and 1.0, e.g. quercetin di- against tri-glycoside
  (Tanimoto 0.983, MCES 12).
- Such pairs can straddle an MCES split, and a MIST-style encoder's target for the held-out molecule is then
  bit-identical to a training target.

## Limitations and caveats

- **Library composition.** Both libraries have skewed mass distributions, and the COCONUT arm has spectra for
  only 19.4 % of its structures.
- **Possible conflict of interest.** The authors are Matterworks employees or shareholders; the paper states
  no product.
- **Scope.** It measures split structure only. No model is evaluated on the drifted splits, so its effect on
  reported accuracies is argued, not measured.
- **Threshold choice.** The T = 5 alternative trades novelty for size. The paper does not propose a
  scale-invariant criterion, only asks for one.

## Relevance to CASMI

- **Hardest honest split.** This paper is about the split, not a model. Its finding: an MCES-10 split rebuilt
  on today's libraries is small and heavy. Published "MCES-split" de novo numbers (MassSpecGym on 29–35k
  structures) are not comparable with a rebuild on 200k+.
- **Leakage it exposes.**
  - Fingerprint-identical homologues (CH2 or sugar repeats) cross MCES-10 splits, so MIST-conditioned
    generators see bit-identical targets in training.
  - The share is small (0.25 % of the holdout at T = 10) but systematic. It falls in our natural-product
    classes: glycoside series and fatty-acyl homologues.
- **For our own splits.**
  - Our series hold-outs (novel_z, scaffold or near-neighbour) are single-linkage-like constructions on a
    library that is mostly Enveda-180.
  - The paper predicts that held-out truths under such rules are heavier and rarer than the hidden set. We
    should check the mass AUC of our held-out panels against the test's mass distribution before reading their
    MRR as hidden-like.
  - Their T = 5 result says a lower absolute threshold, or a size-normalised one, gives a usable, nearly
    mass-unbiased split that is still far less familiar than a random split.
- **Reach versus verification.** No direct evidence. Indirectly, the giant component at T = 10 (95.5 %) says
  almost every library structure is within 10 bond edits of another one. That is the same density that makes
  edit-based search (GEMS, FOAM) reach far on benchmarks. Novel truths outside that component are,
  by construction, the heavy, sparsely neighboured ones where edit reach is lowest.

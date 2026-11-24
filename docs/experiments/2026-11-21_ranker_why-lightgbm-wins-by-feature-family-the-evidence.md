---
date: 2026-11-21
line: ranker
arm: why-lightgbm-wins-by-feature-family-the-evidence
status: legacy
result: e-m1 gain over omni (+.186 boardw) mostly catalogue then forward; catalogue Shapley negative on C3 (np -.082, pub -.080), class oracle +.0125 boardw; evidence out of fold np .742 vs in-sample .982; limit is sample size; neural stage 2 shelved
topics: ranker-gbdt, catalogue-prior, decision-layer-2q, c3-absent-truth
moved_from: ABLATIONS.md line 31537 at b2b89c7b
---
### 2026-11-21 · ranker: why LightGBM wins, by feature family; the evidence bound · read

Lead (bb8aca15; b7278aa6, 9770a861 (1) and (2)). CPU only.
- Scripts: `diag/{family_contrib,family_shapley,family_class_oracle,evidence_bound,evidence_bound_alloof}.py`.
- Outputs: `diag/family/{family_contrib.npy,family_shapley.json,class_oracle.json}`, `diag/bound/evidence_bound.json`.
- Reads: + 2q best-of, unweighted per pool × class. boardw is the lab's obscurity-weighted board mix.

**Decomposition.** e-m1@300's out-of-fold score is split by TreeSHAP (`pred_contrib`) into bias plus 8 family sums,
and the sum reproduces the stored OOF to within 7.8e-7. A coalition scores rows by bias plus its families'
contributions. The Shapley value is a family's average marginal read over all 256 coalitions. This explains the
fitted model's score; it is not a refit without the family.

| Shapley (+2q) | np/C1 | np/C2 | np/C3 | pub/C1 | pub/C2 | pub/C3 | e180/C2 | boardw |
|---|---|---|---|---|---|---|---|---|
| catalogue (pc/coconut/lotus/seed counts, memberships, NP-likeness, pathways) | +.360 | +.271 | **−.082** | +.280 | +.193 | **−.080** | +.058 | +.184 |
| forward | +.189 | +.149 | +.116 | +.163 | +.141 | +.107 | +.167 | +.152 |
| omni | +.121 | +.112 | +.168 | +.075 | +.102 | +.116 | +.179 | +.122 |
| generation (routes, guided) | +.148 | +.118 | +.248 | +.084 | +.067 | +.115 | +.067 | +.091 |
| formula/list | +.062 | +.067 | +.040 | +.065 | +.075 | +.029 | +.111 | +.070 |
| analogs | −.003 | +.087 | +.153 | −.001 | +.075 | +.090 | +.114 | +.053 |
| inverse | +.064 | +.072 | +.028 | +.104 | +.082 | +.070 | +.145 | +.052 |
| library | +.027 | +.056 | +.049 | **−.006** | +.053 | +.036 | +.055 | +.030 |

| coalition (+2q) | np/C1 | np/C2 | np/C3 | pub/C1 | pub/C2 | pub/C3 | e180/C2 | boardw |
|---|---|---|---|---|---|---|---|---|
| full (e-m1@300) | .975 | .940 | .729 | .772 | .797 | .489 | .903 | .764 |
| omni_total alone (the omni model as it stands) | .630 | .699 | .633 | .532 | .567 | .443 | .830 | .578 |
| the five spectral families | .725 | .812 | .742 | .564 | .688 | .525 | .879 | .634 |
| the three non-spectral families | .958 | .927 | .550 | .726 | .675 | .235 | .551 | .676 |
| without catalogue | .814 | .820 | **.826** | .596 | .703 | **.543** | .887 | .661 |
| without library | .988 | .936 | .722 | .789 | .787 | .486 | .902 | .765 |

- **e-m1's gain over omni (+.186 boardw) is mostly catalogue, then forward.**
  - The spectral families together reach .634 and the non-spectral ones .676. Each needs the other, since full is .764.
  - The GBDT's job is the combination, not anything inside the spectral channels. The spectral coalition, read as
    a sum, already beats omni_total by +.056 boardw.
- **The catalogue family is negative on C3.** Removing its contributions lifts np/C3 by +.097 and pub/C3 by +.054.
  - C3 truths are absent from every catalogue, and the fit has learned a membership intercept that a C3 list's
    catalogued rivals collect.
  - That is P6's failure mode (in_pubchem −3.36) inside the GBDT: one prior weight across classes.
  - Class oracle (`class_oracle.json`): catalogue removed on C3 queries only, every other cell untouched, gives
    boardw .7761 against .7636 (+.0125). The class is known there, so this is the ceiling of class-dependent prior
    weights over e-m1's own contributions, not a deployable read.
- **Library is negative on pub/C1** (−.006, and "without library" reads .789 against .772).
  - 86 of 136 pub C1 queries have rival references from the query's own collection, which the served mask keeps,
    while the truth's own collection is always withheld (`c1_loco/`).
  - The rivals get the acquisition match the truth can't. This is C1 plan step 1's subject (`c1_plan.md`).

**The evidence bound.** The fits use the 876 np + e180 queries with a listed truth, full lists, unweighted LambdaRank.
Evidence-only means the 147 columns of omni, inverse, forward, library, analogs and formula/list, minus
formula_literature, formula_np and formula_library.

| fit (+2q) | np/C1 | np/C2 | np/C3 | e180/C2 | e180/C3 | np | e180 |
|---|---|---|---|---|---|---|---|
| evidence, in sample: A (31 leaves, 300 rounds) | 1.000 | .993 | .962 | .957 | .239 | .982 | .624 |
| evidence, in sample: B (255 leaves) and C (1,023 leaves, min 1 row) | 1.000 | 1.000 | .979 | .965 | .239 | .992 | .628 |
| all features, in sample: A | 1.000 | .996 | .974 | .961 | .239 | .988 | .626 |
| **evidence, out of fold: A** | .774 | .767 | .699 | .833 | .207 | .742 | .542 |
| **all features, out of fold: A** | .958 | .956 | .750 | .909 | .197 | .876 | .578 |
| e-m1@300 (all pools, cleared copies, mean-1 weights) | .975 | .940 | .729 | .903 | .199 | .864 | .576 |

- **In sample, every capacity memorises.** Already at e-m1's capacity, every cell reaches its listing ceiling
  (np/C3 .979, e180/C3 .239: 111 of 464 have a listed truth).
  - So the shelve test as set ("under about .4 on np") passes trivially, and the in-sample number carries no
    information about what a combiner can do.
- **The informative bound is out of fold at fixed capacity: .99 in sample against .74 out of fold.** The limit is
  generalisation from about 900 lists (or about 2,230 with pub), not capacity.
  - A more expressive learner over these inputs moves along the axis that already saturates. The neural set ranker's
    measured memorisation (train RR 1.0, −.048 boardw) is this same fact.
- **What the priors add out of fold:** np +.134. Most of it is on C1 (+.184) and C2 (+.189); np/C3 gains only
  +.051, and e180/C2 +.076.
  - On np/C3 the evidence alone is within .03 of e-m1 (.699 against .729).
- **Trained on np + e180 only, unweighted and without copies, all features out of fold match e-m1** on np (.876
  against .864) and e180. That is not a better recipe: it fits dev np's membership distribution without the
  cleared-copy hedge that e-m1 carries for non-member hidden NP. It suggests pub training adds little that the np
  and e180 reads can see, but the hedge confounds that: the two fits differ in copies and weights as well as pools.

**Reading.**
- The binding limit on obscure NP is the evidence and the sample size, not the combiner's capacity.
- What a better decision layer can still buy is structural: prior weights that depend on class (the C3 catalogue
  penalty, ceiling +.0125 boardw with the class known, +.10 on np/C3) and on reliability, at low capacity.
- That is the §5 PoE form (lead, fda96696), not a set transformer.
- The neural stage 2 is shelved on this reading, not on the .4 rule.
- The PoE arm needs the class read from the query, not given: P(C3 | list) from the list's own evidence (best
  catalogued row's spectral margin, list composition). Its value is bounded by how well that is predicted.

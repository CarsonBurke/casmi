# E2S target design: what the one model must compute to rank the truth first (2026-11-15, lead)

Decided after a first-principles draft (`data/tmp/fast_20261114/design/target.md`) and three independent red teams:
- information sufficiency (`data/tmp/fast_20261114/design/redteam_info/`: scripts and parquets);
- the kinetics head (`data/tmp/fast_20261114/design/redteam_kin/`: free-parameter fits to real energy series);
- populations C1/C2/C3 (no new measurement).

It supersedes the scorer parts of `fragment-kinetics-trainer-2026-11-12.md` section 4. Its sections 2, 3 and 5-8 still
hold except where this doc says otherwise.

"M" marks a measurement; "I" an inference. Sizes are hidden-set MRR unless stated.

## What the evidence settled
- **No fixed ceiling.** The replicate oracle (.85 among near rivals) compares one spectrum with one by cosine, among
  database rivals. Multiple adducts, analogs and the prior all push past it (M: an opposite-polarity pair adds
  +.08/+.11; spectrum + prior + analog reaches np C2 .921 against W1 .820).
- **Unexplained intensity depends on the candidate.** On 1,500 kgroups groups (M, sqrt weights, 30 ppm):
  - the truth's ≤ 3-cut items explain .767 (other) / .789 (e180);
  - the formula's full subformula lattice explains .864 / .910;
  - 10-12 % of the truth's weight sits on lattice subformulas its items cannot reach;
  - rivals tie the truth exactly in .30 of non-e180 cases.
- **Spectra of one query are dependent.** The between-spectrum correlation of the truth-vs-rival margin is .86 for the
  same adduct on e180 and .68 on other, and .38-.48 across adducts (M). An independent sum counts one piece of
  evidence about n times.
- **Isotopes are mis-annotated.** 15 % of e180 weight is on 13C peaks; at 30 ppm, H-shift items absorb 10 points of it
  (M).
- **The kinetics form works; the scalar-T-only form does not** (M, held-out timsTOF energies, sqrt cosine):

  | model | cosine |
  |---|---|
  | energy-blind | .732 |
  | E2 nonparametric mix | .840 |
  | one Arrhenius term per peak, one T | .867 |
  | + per-peak instrument offset | .901 |
  | + a second temperature-like axis per fragment | .911 |
  | replicates | .956-.964 |

  - Rise-then-fall needs no extra form: a softmax over Arrhenius terms is concave in 1/T. A curvature term hurts
    (-.005).
  - Low-m/z transmission on timsTOF is over-predicted by 2.4 nats at 10-20 % of the precursor m/z.
  - [M+Na]+ is not [M+H]+ at another T: only 20 % of its intensity is on [M+H]+'s peaks, and shared barriers lose
    on 64 % of spectra.
- **The current pair head uses the acquisition.** Dropping CE costs -.026, and swapping the domain row -.027 to
  -.046 (M). The "FiLM condition-independent" reading covered only gamma under a library swap, and "pair state ~2-D"
  is a participation-ratio artefact (n90 7, n99 44). The replacement is justified by the measurements above, not by
  those readings.
- **Learned plausibility priors have failed on the LB** (M):
  - the env prior's NP-likeness reward cost -.017 on e180 C2;
  - popularity alone scores .81 on the np pool but .12 on the LB.

  Probe-supported structure: COCONUT/LOTUS members hold .30-.68 of truths, PubChem-only truths ~.09, and generated
  truths add .01-.035.
- **References.** Failures' winners have library spectra 32-40 % of the time, against 3-7 % for the truth (M). So a
  bonus for having references repeats a known leak.

## Decisions

### 1. Decision rule
score(c) = λ · log prior(c) + τ · L(c) + R(c), with a softmax over metric keys (log-sum-exp over a key's drawings:
334 of 2,212 queries have several true rows).
- **L(c):** the query likelihood under a shared query latent z. z is inferred from the query's spectra alone, so it
  is candidate-independent and cannot be bought. Spectra enter with learned reliability weights (stepped spectra
  down-weighted: a stepped spectrum is ~the sum of its energies, cosine .94-.99). This uses the effective number of
  spectra, not n.
- **R(c):** the listwise discriminative readout over (fragment, peak) edges. It is kept because the listwise readout
  beat the summed likelihood, .381 against .301 (M).
- **λ, τ:** fitted jointly with the likelihood frozen.
- **No cross-candidate judge.** The standalone judge arms were dropped on measurement (e2s-design status table).

### 2. Observation model (per query, candidate-independent)
- **Every peak is a density in m/z.** A spectrum-only noise component (the per-peak gate, never a molecule gate),
  instrument-specific tolerances, and a precursor ppm term. This makes candidates of different formulas comparable:
  the hidden lists hold ~29 formulas, though the truth's formula ranks first 96-99 % of the time.
- **Isotope sub-items.** Each item has exact 13C/heavy-isotope satellites computed from its formula. They are not
  learned.
- **Absence is evidence only above the detection limit.** The detection limit is modelled per spectrum from its
  intensity floor and peak cap. The fixed top-128 cut goes: 67 % of e180 spectra hit it.

### 3. Emission support (per candidate)
- **Two kinds of rows.** Fragment rows: ≤ 3 cuts, ±3 H, water losses, carrier. Lattice rows: every other subformula
  of the formula, with a structure-dependent rearrangement mass via the factorised e(u, a) · ψ(c) path. The rows are
  normalised together, so predicted-but-missing ions are paid for in probability.
- **Fragments pool to formula rows** before anything spectrum-dependent (~262 rows against ~638 fragments a
  molecule, M).

### 4. Kinetics head (per fragment row × spectrum)
For fragment f, item i, spectrum x, adduct class a(x) (protonated, Na/K, NH4, deprotonated, anion adduct) and domain d:

  logit = α[f,i,a] − (E[f,a] − κ[f,i,a]) · u1(x) − η_f · u2(x) + ⟨w_f, r(x)⟩ + τ_d(m_fi / m_prec) + τ'_d(m_fi / m_prec) · u1(x)

- **u1 = 1/T(x):** a monotone map of CE, mass^.7, instrument and adduct, plus the query latent z.
- **u2:** a second learned monotone scalar of (CE, instrument).
- **r(x) ∈ R^8:** dropout to "unknown".
- **τ_d:** an 8-knot spline per domain over relative m/z, with its 1/T slope and the precursor bin.
- **Barriers per adduct class:** the trunk emits E, α and κ per class; a query uses one or two classes.
- **Cost:** ~10 FMA per (row, spectrum) + ~3 per valid item, ≈ 136 FMA against ~22k MAC for the current head: ~150x
  cheaper per pair.

### 5. Structure side (per candidate, spectrum-independent)
- **Trunk:** the graph transformer.
- **Fragment encoder:** keeps the fragment's atom content (inside means and attention pooling) and the cut, count and
  formula blocks. Nothing a fragment's state can know is removed. The cut-only encoder is rejected: for ring cuts it
  cannot reproduce the fragment's atom sums.
- **Exact speed options, same function:** per-atom projection of the mean blocks, then pooling.

### 6. Reference and analog channel (all cells, symmetric)
- **Own references (C1):** they update f_c rather than add a bonus. Fit the candidate's per-row kinetic numbers to its
  own reference spectra at the reference's acquisition, then evaluate at the query's.
- **Analogs (C1-C3):** atom-match the candidate to library analogs and translate the analogs' measured-minus-predicted
  residuals onto the candidate's formula rows (unshifted and shifted by the formula difference). This is the archived
  `judge.reference_features` (a)/(b) design, worth +.06-.09 on ≤ 3-atom edits (M).
- **No candidate ever carries a has-spectrum flag.** Training hides own spectra at the serving share; every kgroups
  truth is a library molecule.

### 7. Prior
log prior = β_class + γ · min(log1p(literature), cap).
- **Classes:** COCONUT∪LOTUS, PubChem with literature, PubChem without, generated (one exchange), generated (deeper).
- **No NP-likeness or learned plausibility term:** they are what failed on the LB.
- **β initialisation:** analytic, log(π_class / n_class) per list.
- **Fit:** the ~6 scalars with the likelihood frozen, on the selection mixture reweighted to the probe-implied
  composition. The prior must reproduce the five LB probes.
- **Selection cells:** e180 C2, low-literature np/pub C2, truth-deleted C3.
- **The learned prior head of the trainer doc is dropped:** it learns "was measured".

### 8. Training
- **Listwise CE negatives:** from the whole serving window (multi-formula) at current weights, with a sampled softmax
  and log-Q correction. Not only 32-64 same-formula quota rows.
- **Kept from the trainer doc:** source parity and truth deletion.
- **Gates:** the NLL guard, stratified per (domain, adduct) cell.

### 9. Generation (C3)
- **Reach stays the generator.** The one model chooses which seeds and neighbouring formula slices to open (truth-free
  seed search +.03, M) and ranks products within a site through the analog channel.
- **No budget guidance, no k-site edits, no de novo writer** (measured nulls).

## What only training settles
- Whether the trunk can predict per-class barriers, η and w from structure. The fits used free per-peak parameters, so
  they bound what the form can express, not what it learns.
- The rearrangement-mass path's gain (the ~10 % of weight off the fragment items).
- The query latent's and reliability weights' gain over independent spectra.
- The analog channel's size on timsTOF queries.

Each is one paired arm against the arm without it, at fixed data.

## Order (each change measured against the one before it, paired)
1. Observation model (2) and the kinetics head (4) on the rung-1 trunk: the head is ~150x cheaper per pair, so the
   step gets faster too.
2. Emission over the lattice (3).
3. The query latent and reliability weights (1).
4. Reference and analog channel (6).
5. Prior fit (7) and negatives from the whole window (8).

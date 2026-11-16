# Omni: one model, built whole (decided 2026-11-15, lead; revised after red team)

Replaces the serial "Order" of `e2s-target-design-2026-11-15.md`, in which rungs 2, 3, 4 and 5 were each retrofitted
onto the fwd-v2 trunk. That design's sections 1-9 stay the specification of what is computed. This doc decides how it
is built: one network in one package (`casmi.omni`), trained in one run, with every component switchable. Red team:
`data/tmp/omni_redteam_20261115/` (measurements `c1_struct_only.*`, `s0_recall.*`).

## Why a rewrite and not rungs
- **Rung 1: fwd-v2's form has stopped improving.** The likelihood-only arm on the fwd-v2 architecture (job 20584)
  matched fwd-v2 (sel .698 against .701). Sel plateaued by step ~6,000 of 16,400 while training NLL kept falling
  (.75 to .52), and it does not memorise (members minus held-out .011 ± .023 nats/spectrum). Size is not the limit:
  at d 512 and 12 layers, sel is .699 against .702 at step 9,000, while training NLL falls further (.486 against
  .608; ABLATIONS "One-model toy tests").
- **The components depend on each other.** Lattice rows only mean something under a normalised observation model.
  Reliability weights need the query latent. The readout only helps under an objective in which structure-only terms
  cancel.
- **Built-in control.** With every switch off, omni is the rung-1 network (a test asserts equal outputs).
- **Code is built whole; evidence comes from cheap runs.** A rung-1 run is ~6 GPU-minutes of steps. So the runs are an
  additive ladder plus removal arms on the finished code (about 10 runs, hours), which attributes each gain or loss.
  Building in serial cycles was the cost; runs are not.

## Constraints from measured failures (binding)
- **C1: discriminative losses learn structure-only cues.**
  - E3's rank arm: +.068 with its own spectra, +.030 with donor spectra. The judge arms learnt "looks generated".
  - kgroups lists hold 4.9 truths with spectra against ~55 rows without, so 93 % of candidate-direction negatives have
    no query direction.
  - Graph counts alone separate truths from those rows at AUC .69-.75, a lower bound for a graph transformer
    (red team, measured).
  - So the candidate-direction CE is trained on donor-centred scores, s(i, c) − mean over j ≠ i of s(j, c), where j
    are the group's other same-formula members' spectra. Any f(c) then cancels exactly; inference uses raw scores.
  - Every row (database, truth, generated) is drawn through one drawing path. Source parity alone cannot cancel
    "looks generated": a regenerated truth is the same graph.
  - R reads S detached by default; gradients-on is an arm (E3 lost .07 on e180).
  - Gate: the swap control's gain is under 1/3 of the own-spectra gain.
- **C2: scores not grounded in fragments fail.** E2S t1 .021, slice scorer s0 .097 and judge J .174, against fwd_ll
  .257 (np/pub same-formula macro). The core score stays a fragment/lattice likelihood. R reads (row, peak) edges.
  - The rung-2 kinetics head adds the molecule state to every formula row (`.worktrees/rung2/src/casmi/forward/kinetics.py:300`),
    so "no global state" is enforced by C1's objective, not by the architecture.
- **C3: no fixed memory term.** H2 (a fixed `ana_wmean` term is a library-series artefact; leave-dataset-out it falls
  on e180 from .445 to .109), H3 (analog residuals move every product of a seed alike: rank −.004 ± .006), F2.
  - Q is candidate-independent, so library rows in Q could reach a candidate only through q_p, which is too weak.
  - Library memory enters as seeds, and own references as F2's calibrated likelihood-ratio term.
  - Library attention in Q is not in build 1.
- **C4: the rivals that cost the most are database rows under the fused rule.** The "23.5 of 30 above the truth are
  generated" figure holds for `fwd_readout` alone. Under W1's fused ranker, database rivals cost np C2 .118 and
  generated .035; on np C3, .288 against .028.
  - Negatives are mined under the full decision rule (prior included), in one or two offline rounds, weighted by what
    actually outranks the truth.

- **C5: the dataset is readable, so dataset × structure is a shortcut.** Leakage audit,
  `data/tmp/leakage_audit_20261115/`.
  - Measured: in training, timsTOF means e180. Q identifies e180 from label-free acquisition fields at AUC .9999,
    and the hidden test looks like e180 by acquisition (mean P(e180) .999).
  - Measured: 46 % of list groups mix e180 and non-e180 members. Structure picks the e180 member at AUC .77.
  - Inferred: donor centring cancels f(c) and g(i), but not d(i)·h(c).
  - So:
    - Matching units hold one dataset class each (e180 or not), costing 6.4 % of members.
    - The library token is removed from every arm, the control included. The control becomes rung 1 without
      library inputs.
    - Instrument domain reaches calibration outputs only.
    - Domain and adduct dropout is 0, since both are always known at test.
    - The query's spectrum count is drawn from the test's 1-9 distribution.
  - The prior is not fitted on S1. Its non-e180 truths are 95 % natural products and none is generated, so a fit
    learns the pool's construction (natural +4.6 nats over pubchem). The fit uses S2, and it has to imply a non-NP
    truth share consistent with the LB's .22.
  - Sel is reported split by rival source, beside a test-conformed np read.

## What it replaces (AGENTS.md's target: one model in place of the pipeline)
| W1 part | omni part |
|---|---|
| forward model (fwd-v2) | E on S rows: fragment + lattice kinetics under the observation model |
| inverse model, first stage | none: E scores the whole database window exactly (all formulas within tolerance) |
| spectral analogs | library structures as seeds; own references through the F2 likelihood-ratio term |
| learned ranker (five-head readout + stage 2) | R + the six-scalar prior inside one decision rule |
| generation (v6 seed choice) | G picks (seed, cut, Δ). The exact enumerator (`casmi.generate.exchange`, fixed vocabulary and library rates) realises the edits; it is the reach generator, kept because de novo writing failed its gate (core ion seen .16 against a .35 line) |

Whole-window cost (inference, to be profiled): ~400 queries × ~11k rows ≈ 4.4M rows. At fwd-v2's T4 step
(.74-.86 ms/row) that is ~30 min on two T4s, plus ~11 min of fragment enumeration. The kinetics head is ~150x cheaper
per pair than fwd-v2's pair head. CPU collation is the unknown. An s0-class cascade at K ≥ 1024 (s0 recall .956 np,
.977 pub, 1.0 e180) is added only if profiling forces it.

## The network
| part | runs | input | output |
|---|---|---|---|
| Q: query trunk | once per query | every peak of every spectrum (no top-128 cut), one token per spectrum | per spectrum: z offset to u1, u2, r(x), detection-floor shift, reliability rho_x; per peak: noise gate g_p, state q_p |
| S: structure trunk | once per candidate, query-free | molecular graph | atom states; fragment rows (≤ 3 cuts) pooled to formula rows; lattice rows for unreached subformulas (psi(c) x e(u, a)); per row and adduct class alpha, E, kappa, eta, w |
| E: emission | per (candidate, spectrum) | S rows, Q's per-spectrum outputs | log p(x \| c, z): kinetics, isotope sub-items, detection limit, per-peak noise (rung-2 code) |
| R: readout | per candidate, top rows | (row, peak) edges: row state (detached), q_p, predicted share, ppm error | one logit, attention-pooled over peaks |
| G: edit head | per (seed, cut) | the seed's rows on each side of the cut; q_p at u and u + Δ | logit that this cut's substituent should be replaced by one with formula difference Δ; seed value = logsumexp over cuts |
| own-reference term | C1 candidates | the candidate's library spectra, refitted per F2 | calibrated log-likelihood ratio |
| prior | per candidate | source class, literature count | beta_class + gamma min(log1p(lit), cap), fitted with the rest frozen |

Decision rule: score(c) = lambda log prior(c) + tau sum_x rho_x log p(x | c, z) + R(c) + own-reference term, softmax over
metric keys.

## Training (one run, one optimiser, shared trunks)
- **A, NLL:** every training spectrum of every library molecule.
- **B, matching:** kgroups units scored k x (k + list rows). The query direction runs over the k members. The
  candidate direction is donor-centred (C1), with list negatives from the offline mining rounds (C4). Truth deletion
  for a C3 share.
- **C, edit:** teacher-forced (seed, truth) one-exchange pairs. The query is the truth's spectra; negatives are the
  seed's other cuts and substituent formulas. Leave-self-out by metric key.
- **Data layer:** a compact pack holding only the rows training reads. The 36 GB pack against ~16 GB of free page
  cache starved the loader (full arm killed for GPU idle, job 20589).
- **Edge count** (`gpumatch.peak_edges`, `EdgeCount`, `ktrain.count_pass`; 2026-11-15):
  - Kinetics isotope rows, 400k real kgroups instances, exact against rung 2's stored counts (0 mismatches).
  - The previous eager form ran 7.6k instances/s and held a (peaks, 42, 32) gather that ran out of memory above
    500k pairs.
  - Now 285k/s on the device, flat from 0.5M to 4M pairs (3.8 GiB at 4M), and 115-143k/s end to end.
  - The changes:
    - windows are searched on the one (instance, mass) key at per-column shifted targets, with no (R, 42) float64
      table, and the end rows are checked exactly (`item_mz`, bitwise `item_table`);
    - edges are a prefix sum of validity;
    - per-instance sums are segment differences, not a scatter;
    - the step is compiled and replayed as one CUDA graph.
  - The universe's 36.6M instances take ~2 min of device time.
  - `match` shares the search, so the training step's matching lost its float64 key table too.
- **Gates:** ktrain's NLL guard, swap gate and e180 rule. Each ladder arm is also read against W1 on the evaluation
  cells (study-weighted headline .5415), not on sel alone.
- **Release:** retrained with the evaluation molecules in (the only timsTOF natural-product spectra).

## Inference: a search under the model
1. Q once.
2. S + E over the whole database window (multi-formula), then lambda prior + tau L.
3. R and the own-reference term on the top 256.
4. Seeds = top database rows ∪ library structures. G ranks (seed, cut, Δ) over them and over the F − Δ neighbour
   slices. The enumerator makes products for the top edits.
5. S + E + R on the products.
6. A second exchange from the top products, only if an offline M4 beam-recall measurement passes once G exists
   (oracle two-exchange ~.70 against .46 for one).
7. Listwise posterior over the union with class priors; top 25.

## Build (`.worktrees/omni`, branch `omni-one`, package `src/casmi/omni/`)
Code for every part is built at once against shared contracts. Runs follow the ladder:
1. control;
2. + E (kinetics, observation, lattice);
3. + matching;
4. + Q;
5. + R;
6. + prior;
7. + G.

Each step also gets a removal arm on the full model.

| file | content | source |
|---|---|---|
| `contracts.py` | batch and output tensor layouts shared by all parts | `e2s.ktrain`, `e2s.kpack` |
| `structure.py` | S trunk, fragment rows, lattice rows, per-class kinetic numbers | `forward.model`, kernels |
| `query.py` | Q trunk | new |
| `emission.py` | kinetics + observation model | rung 2 `forward/kinetics.py`, `isotopes.py` |
| `readout.py` | R | new (edge form) |
| `edit.py` | G and its training pairs | new + `generate.exchange` |
| `model.py` | `OmniModel`, switches, reduction to rung 1 | new |
| `data.py` | compact pack, streams, mining rounds | `e2s.kpack`, `e2s.ktrain` |
| `train.py` | streams A/B/C, gates, CUDA graphs, NorMuon, TensorBoard | `e2s.ktrain` |
| `search.py`, `evaluate.py` | whole-window inference, eval reads against W1 | `e2s.kread`, `generate` |

Once omni beats W1, the dead lines are deleted: `forward/v4*`, `forward/rag*`, `e2s/{model,flow,decode,train,score}`.

## Open, with the measurement that decides it
- **Zero stratum (A) non-database truths vs (B) unlisted PubChem rows.** A W1 lookup favours (A): the shortlist holds
  e180 C2 .966 of truths. An LB probe would separate the two: whole-window top 25 excluding W1's shortlist rows. It is
  a submission, so it is asked before it is sent. The answer decides how much goes into G.
- **H1 failed** (ABLATIONS "One-model toy tests"): a spectrum score over a seed's cuts adds +.017 reach@300 over
  serving (kill line +.02). Cuts are near chance (true cut first .14-.17), and serving order already ranks the best
  reaching seed at median 1. G is last on the ladder, with seeds kept in serving order. A learned G is built only if
  it beats this handcrafted bound offline. Reach on strict cells is limited by seeds that can reach the formula and
  by vocabulary, not by ranking.
- **Library attention:** returns as an arm only if a form exists in which it reaches the candidate's score
  (candidate-side alignment), with a leave-dataset-out read.

## Predictions (written before any omni run)
- Full omni vs the rung-1 control, equal steps:
  - sel +.04 to +.08;
  - generated-rival RR on np/pub C2 +.06 to +.12;
  - e180 C2 within −.01;
  - swap share of the gain under 1/3.
- Against W1 on the evaluation headline (study weights): +.01 to +.04.
- Ladder gains, largest first: E form > matching > Q > R > prior > G on reach.
  - Revised after the kinetics arm (job 20649, written before any omni run): rung 2's emission on rung 1's trunk
    lowers held-out NLL from .98 to .40 nats/spectrum at sel .699 against .700. Its gain is shared across
    candidates. E alone (ladder step 2) is predicted at sel ±.01; the gain is expected from matching and R
    (steps 3 and 5), with E mattering through them (lattice rows and calibrated shares as R's inputs).
- If the full model is under +.02 sel over the control, the ladder says which step failed. A bug or one harmful part
  reads as a failed step, not as "the form is not the limit".

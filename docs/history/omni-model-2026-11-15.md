# Omni: one model, built whole (decided 2026-11-15, lead; before red team)

Replaces the serial "Order" of `e2s-target-design-2026-11-15.md` (rung 2, 3, 4, 5 each retrofitted onto the fwd-v2
trunk). That design's sections 1-9 stay the specification of what is computed; this doc decides how it is built and
trained: as one network, in one package (`casmi.omni`), trained in one run, with every component switchable so that
evidence comes from removing components (AF3-style ablation), not from adding them one at a time.

## Why a rewrite and not rungs
- **Rung 1 says the old form is the limit.** The likelihood-only arm on the fwd-v2 architecture (job 20584) matched
  fwd-v2 (sel .698 vs .701), plateaued by step ~6,000 of 16,400, and does not memorise (members minus held-out
  .011 +- .023 nats/spectrum). More steps or data on that form buy nothing.
- **The components depend on each other.** Lattice rows only mean something under a normalised observation model;
  reliability weights need the query latent; the readout only helps under an objective in which structure-only terms
  cancel. Retrofitting one at a time measures each without its partners, and four serial cycles do not fit before
  2026-12-14.
- **A built-in control.** With every switch off the omni model is the rung-1 network (a test asserts equal outputs),
  so the reference arm is the same code.

## Constraints from measured failures (binding)
- **C1: discriminative losses over candidate sets learn structure-only cues.** E3's rank arm: +.068 with own
  spectra, +.030 with donor spectra; the judge arms learnt "looks generated". So every discriminative term is
  trained so that terms depending on the candidate alone cancel:
  - same-formula kgroups units are scored k x k (k molecules with spectra x k candidates) with a softmax in both
    directions; the query direction cancels any f(c);
  - source parity: a share of units has its truth re-made by the generator from a seed, so "generated" is not a
    negative label;
  - gate: the swap control's gain must be under a third of the own-spectra gain.
- **C2: scores not grounded in fragments fail.** E2S t1 chain rule .021, slice scorer s0 .097 and judge J .174,
  against fwd_ll .257 (np/pub same-formula macro). So the core score stays a fragment/lattice likelihood, and the
  readout reads (row, peak) edges only, with no candidate-global state.
- **C3: no fixed memory term.** H2 (a fixed `ana_wmean` term is a library-series artefact), H3 (nearest-analog
  residuals do not help emission), F2 (own references only as a calibrated likelihood-ratio term, mainly C1). What
  those killed is a hand-built score added to the ranker. Library memory here is attention inside the model
  (the library rows of the Q trunk), trained with row dropout and judged leave-dataset-out; if its removal arm
  shows the H2 pattern (gain only on high-literature cells, loss on e180), it is cut back to seeds.
- **C4: the errors are generated rivals.** On np, 23.5 of the ~30 rows above the truth are generated. Training
  negatives include the generator's products at current weights, under C1's objective.

## What it replaces (AGENTS.md's target: one model in place of the pipeline)
| W1 part | omni part |
|---|---|
| forward model (fwd-v2) | E on S rows: fragment + lattice kinetics under the observation model |
| inverse model / retrieval / first stage | the retrieval head: Q's query vector against S's cached structure latents. It ranks whole database windows and the neighbour-formula slices (the seeds) by a dot product, and is the cascade's first stage |
| spectral analogs | Q attends to the K nearest library spectra as extra rows (cached library latents: spectrum and structure) |
| learned ranker (five-head readout + stage 2) | R + prior inside the decision rule, trained listwise |
| generation (reach v6 seed choice, exchange) | G writes edits on seeds (cut + substituent formula); the exact enumerator realises them; recycling makes a second exchange |

## The network
One parameter set. Two trunks (query and structure) and the heads that read them.

| part | runs | input | output | replaces |
|---|---|---|---|---|
| Q: query trunk | once per query | every peak of every spectrum of the query (no top-128 cut), one token per spectrum; plus K library rows (nearest library spectra by the retrieval head, each with its structure's cached S latent), aligned to the query's items at shift 0 and at the formula difference; row dropout k ~ U[0, K], own and same-dataset rows removed in training | per spectrum: z offset to u1, u2, r(x), detection-floor shift, reliability rho_x; per peak: noise gate g_p and state q_p; a query vector v_Q per formula hypothesis | `PeakNoise`, the acquisition encoder, independent spectra, the analog features |
| retrieval head | per (query, structure) | v_Q and S's pooled latent h_c | <v_Q, h_c>: whole-window first stage and seed scoring over neighbour slices; trained in-batch contrastively both ways (C1) | inverse model, first stage |
| S: structure trunk | once per candidate, query-free (cacheable) | molecular graph | atom states; fragment rows (<= 3 cuts) pooled to formula rows; lattice rows for unreached subformulas (psi(c) x e(u, a)); per row and adduct class alpha, E, kappa, eta, w | fwd-v2 trunk + pair head |
| E: emission | per (candidate, spectrum) | S rows, Q's spectrum outputs | log p(x \| c, z): kinetics head, isotope sub-items, detection limit, per-peak noise (rung-2 code) | fwd-v2 pair likelihood |
| R: readout | per candidate on the top rows | (row, peak) edges: row state, q_p, predicted share, ppm error | one logit, attention-pooled over peaks; no global candidate input | the W1 five-head readout |
| G: edit head | per (seed, cut) | the seed's rows on each side of the cut, q_p at u and u + Delta | logit for "this cut's substituent is wrong and the right one has formula difference Delta"; seed value = logsumexp over cuts | v6 seed choice |
| prior | per candidate | source class, literature count | beta_class + gamma min(log1p(lit), cap); fitted with the rest frozen | env prior |

Decision rule: score(c) = lambda log prior(c) + tau sum_x rho_x log p(x | c, z) + R(c), with a softmax over metric keys.

## Training (one run, one optimiser, shared trunks)
- **A, NLL:** every training spectrum of every library molecule.
- **B, matching:** kgroups units, k x k both directions (C1), plus list negatives (database isomers and the
  generator's products, refreshed at current weights every N steps) in the candidate direction. Truth deletion for
  a C3 share; source parity.
- **D, retrieval:** in-batch contrastive v_Q against h_c over every query and molecule in the batch, both
  directions, plus the window's hard rows; it trains Q's query vector and S's pooled latent.
- **C, edit:** teacher-forced (seed, truth) one-exchange pairs. The query is the truth's spectra; negatives are the
  seed's other cuts and substituent formulas. Leave-self-out by metric key.
- Q is trained through A, B and C. R and G read S and Q with gradients on (the C1 objective is what makes that
  safe); a switch detaches them, AF3-style, if the NLL guard trips.
- Gates (kept from ktrain): NLL guard against the control, swap gate, sel on the held S1 groups, e180 rule.

## Inference: a search under the model
1. Q once (library rows found by the retrieval head against the cached library latents).
2. Retrieval head over the whole database window (all formulas within tolerance) from cached h_c; S + E on its top
   rows (or every row, if the T4 budget allows); cascade on lambda prior + tau L.
3. R on the top 256.
4. Seeds = top database rows ∪ library-row structures ∪ the retrieval head's top rows of the neighbour-formula
   slices. G ranks (seed, cut) over the seeds and the F - Delta
   neighbour slices; the exact enumerator (`casmi.generate.exchange`) makes products for the top edits.
5. S + E + R on the products; a second round (recycling) seeds from the top products.
6. Listwise posterior over the union with class priors; top 25.

## Build (`.worktrees/omni`, package `src/casmi/omni/`)
| file | content | source |
|---|---|---|
| `structure.py` | S trunk, fragment rows, lattice rows, per-class kinetic numbers | `forward.model`, kernels |
| `query.py` | Q trunk, library rows, query vector | new |
| `retrieval.py` | retrieval head; cached h_c for the database and library | new |
| `emission.py` | kinetics + observation model | rung 2 `forward/kinetics.py`, `isotopes.py` |
| `readout.py` | R | new (edge form) |
| `edit.py` | G and its training pairs | new + `generate.exchange` |
| `model.py` | `OmniModel`, switches, reduction to rung 1 | new |
| `train.py` | streams A/B/C, gates, CUDA graphs, NorMuon | `e2s.ktrain` |
| `search.py`, `evaluate.py` | inference and the selection/eval reads | `e2s.kread`, `generate` |

Once omni beats W1 on selection, the dead lines are deleted rather than kept: `forward/v4*`, `forward/rag*`,
`e2s/{model,flow,decode,train,score}`.

## Predictions (written before any omni run)
- Full omni vs the rung-1 control at equal steps: sel +.04 to +.08; generated-rival RR on np/pub C2 +.06 to +.12;
  e180 C2 within -.01; swap-control share of the gain under 1/3.
- Removal arms, largest first: emission form (kinetics + observation + lattice) > C1 matching > Q latent and
  reliability > R > edit head on reach.
- Kill: full omni under +.02 sel over the control means the form is not the limit either; the next suspect is the
  data (spectra per molecule), not more architecture.

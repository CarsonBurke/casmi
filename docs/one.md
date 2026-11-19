# The one model: design, plan to 100%, milestones

Maintained design of the model the project is building (`src/casmi/one/`, branches `one`, `forward`, `decide`,
`novel-read`). Lead's working copy with full reasoning: `data/tmp/aligned_20261116/agents/lead/TARGET.md`;
independent design that converged on it: `agents/designer/DESIGN.md` (rev 2). Measurements go in ABLATIONS.md and
`data/tmp/aligned_20261116/predictions.md`; this file states what is decided, why, and what would change it.

## The model
One posterior, one network:

    log p(G | Q) = log F(Q | G, source, CE) + log pi(G) - log Z(Q)

- **Trunk T.** One equivariant graph transformer over the precursor formula's heavy atoms, with a noise-level
  embedding and optional cross-attention to every peak of every spectrum of the query.
  - t = 0, no spectrum: T(G), a structure latent, cached once for the whole 91M structure store.
  - t > 0, with spectrum: the writer q(G | Q), discrete diffusion over bond orders and H counts on the known atom set.
  - Spectrum dropped (condition dropout): p_chem(G), the chemistry prior for structures in no catalogue.
- **Forward readout F** reads T(G) and emits a normalised distribution over fragment-formula peaks for every energy,
  conditioned on source/lab and CE. Conditioning is safe here because G is given: the source cannot act as a structure
  prior. Basis: M1 (agents/m1/results.md): the transfer step is acquisition/lab (3.3-3.7x), not instrument type (1.07x).
- **Prior pi** = logsumexp(log w_cat + log p_cat(G | catalogue facts), log w_new + log p_chem(G)). The catalogue facts
  (literature, organism, membership) carry most of the .832 fusion's gain over single scorers and are absent from every
  single model so far. They are fitted on S2 and constrained to the hidden set's non-listed share.
- **Decision rule.** Exact F + pi over the whole exact-mass window of the store, plus q's samples. Softmax over metric
  keys, top 25. No shortlist, so no recall loss before scoring.

How F fits in: F is the evidence term of the posterior. It is not a separate model beside the writer. It does three
jobs.
1. It scores every candidate, whether from the database or written by q.
2. It shares T with q and p_chem, so better structure latents improve all three.
3. It supplies the importance weights F * pi / q that train q on unlabelled spectra (wake-sleep), the only signal for
   regions with no labelled structure.

So F's fidelity bounds both the ranking and the writer's novel reach.

## Why this can approach 100% (structural ceilings)
- Support. Every graph over the formula is in q's support. The precursor formula is right 97-100% of the time;
  otherwise the rule marginalises over the top formulas. Every store structure is in the window. No component can
  exclude the truth by construction.
- Information. Same-instrument replicates lose to a measured same-formula rival .001-.011 below Tanimoto .5, and
  .09-.20 at .5-.85 (e180). On host synthetic chemistry every scorer reaches .94-.99. The remaining floor (~.12 within
  one acquisition, NP rivals) is the prior's job: catalogue facts and p_chem.
- Legacy forms (SMILES writer, fwd-v2, W1 ranker) are baselines on identical rows, never components.

## Where the hidden weight is lost (what each milestone targets)
- Reach. P-A .417 / P-B .012 (11-12): hidden loss is mostly truths not listed, not ranking.
- Tail probe (58526901, 11-18): W1's top-formula rows 26-500, ordered by the c2 writer: public .018. That is above P-B
  (.012) and the local-scaled prediction (~.010, range .005-.02), and below the .03 line that would mean many hidden
  truths sit there. Reading: few hidden misses are in W1's lists; most are absent. So reach of structures the database
  and edits lack is the lever (~.21 of hidden weight may be series-absent, inferred by novel-eval).
- Ranking among near rivals (NP .5-.85 Tanimoto): F fidelity on the Enveda condition plus pi.

## Milestones (in order of dependence; each read standalone against what it replaces, identical rows)
| # | Claim | Read | Baseline | State 11-18 |
|---|---|---|---|---|
| A | F on T(G) beats fwd-v2 as a forward scorer | S1 sel, truth NLL | fwd-v2 .750 (e180 .898, other .603) | f0 step 4737: sel .727, NLL .908 vs .986; chain 21291-21298 |
| A2 | F resolves same-formula isomers: window conditional likelihood, F kept normalised so G-only terms cancel | S1 sel + held-out-rival transfer | f0 | E0: F+c .80 vs .73 each, F's wrong top-1 wins by a median .074 nats/spectrum; reweighting pooling <= +.003 (registered, not run); f1 = this arm |
| B | Graph-over-atoms writer q beats the SMILES writer on novel reach | reach@K, RR on series-held-out cell | SMILES writer on novel_z hold-out (novel-trunk 21316-21326) | w0 waits on profile 21314 |
| C | pi head + exact decision rule, single model, end to end | harness (decide branch) | fwd-v2 + c + d + meta fusion .832; W1 | harness done (17 tests); waits on A, B checkpoints |
| D | F, q, p_chem trained in one run on one trunk without interference | each readout vs its standalone run | A, B | after A, B |
| E | Wake-sleep on unlabelled spectra raises novel reach | series-held-out cell | D | after D; leakage audit first |
| F | Kaggle kernel of the one model; submit only on a large expected gain | public LB | W1 .484 / fused .498 | after C |

Learned instruments, not hardcoded paths: the writer may attend to and copy from retrieved structure and spectrum
latents. It is trained with the truth never retrievable, and judged on the series-held-out cell beside an in-database
cell (amendment, 11-18).

## Guard against drifting back to small local changes
- A run is justified by the milestone it moves and the ceiling it removes. It is not justified by a fusion gain or by
  tuning a legacy part.
- Comparisons use identical row sets. A gain fused with W1 is a diagnostic only.
- Corrections taken (do not repeat):
  - Comparing across row sets ("every form ~.70-.73").
  - Letting database or edit data define the generative mechanism.
  - Hardcoding database-blindness instead of a learned instrument.
  - Treating cost thresholds as targets: every gap to the analytic minimum is waste.
- Open questions that would change the design:
  - Does F alone reproduce the writer's +13 nats on host chemistry? If not, q may need to be a score as well as a
    proposal.
  - Is the representation (graph against SMILES) what limits novel reach? Milestone B decides.
  - Cost of exact F over the whole window on 2 T4 (omni estimate ~30 min for 4.4M rows at fwd-v2's step).

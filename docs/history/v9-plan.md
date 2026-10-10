# Omni v9: the critic on in-domain episodes

> Dated execution plan. Preserve its original predictions and gates; results/status are recorded
> in [ABLATIONS.md](../../ABLATIONS.md). Current research hypotheses live in [research.md](../research.md).
> Amend an affected execution protocol explicitly before running it.

Successor to v7 (`casmi.critic.seven`, ABLATIONS.md "V7 full run"). The plan was written after a five-agent
review of v7 on 2026-10-07: diagnostics, code audit, data strategy, architecture and systems. The outputs are
in `data/tmp/v9_{diag,audit,data,arch,sys}/`.

## What v7 left

On val_v7, fused v7 is 0.663, against 0.640 for the constant and 0.617 for the deployed pipeline. The critic's
whole contribution is +0.0225 ± 0.008, and it exists by step 500.

The binding constraint is the training lists, not the architecture:

- **The critic memorises.** Real lists reach 0.91 train MRR on np against 0.47 held out, and the gap grows
  from 0.07 to 0.44 over training. Real lists are about 2.7 per step; each np owner is seen 12 times.
- **Simulated lists are a different, easier task.** Train MRR on them is 0.92. Simulated top-20 lists differ
  from real ones:

  | | Simulated | Real |
  |---|---|---|
  | Natural-product database share | 0% | 40–67% |
  | Median Tanimoto to the truth | 0.23 | 0.48 |
  | Novel-truth share | 0.07–0.10 | 0.43 np, 0.26 pub |
  | Tanimoto above 0.7 (novel truths) | 53% | about 5% |

  The novel truths are hubs: their generated competitors are the 32 products nearest to them.
- **The simulated owners are not natural products.** Only 3.2k of the 25k COCONUT/LOTUS corpus structures are
  in the rank fold. The other 19.7k train only the likelihood.
- **The target is the same-formula, same-nest rival.** It holds 77% of the residual loss and has a ceiling of
  +0.15. Most of that comes from rivals that are dissimilar to the truth (Tanimoto below 0.5), where the
  spectrum should decide, not from near-isomers (+0.035).
- **The nest decision has a ceiling of +0.09 but nothing reaches it.** Its AUC is 0.66–0.75 and a gain needs
  0.85 or more. That is a separate track.
- **Fusing the existing scores further is exhausted** (−0.0035).

## v9 changes

### Data: natural-product episodes

1. **Rank fold rf2** (`casmi.omni.fold`, `np_fraction=0.5`):
   - Half of the trainable COCONUT/LOTUS structures outside the evaluation queries join the fold (10,712 of
     21,425), besides 15% of the rest: 46,961 in the fold, 216,275 left to the likelihood. All of them would
     leave the forward initialiser no natural-product chemistry.
   - The forward initialiser `runs/forward/v2_rf2` is retrained on `data/splits_rf2` with v2's recipe. It was
     auto-culled at step 4,165 (EMA val_ll -1.449, against -1.400 for `v2_rf` on 22% more structures).
2. **Owner weights** favour natural products and the test's adducts and masses (`casmi.critic.episodes
   --np-factor 8` on the rf2 fold): natural products are 23% of the owners and 68% of the weight.
3. **Novel share.** Simulated owners' novelty is assigned per epoch toward the test's share (0.4), but at most
   half of an epoch's regenerable owners are drawn novel (`novel_cap`). Only about 6,600 of an epoch's 21,300
   simulated lists can be novel, so 0.4 would make every regenerable owner a novel truth in every epoch: the
   owner's identity (92% natural products) would tell its nest. The share reached is logged.
4. **Realistic nests** (`casmi.critic.realism`). Per owner and kind of truth, a pool per nest of a real
   nest's size (64; a real top-150 list holds a median 58-71 database and 66-74 generated candidates) whose
   Tanimoto to the owner is distributed as a real top-150 list's candidates of that nest are to a truth of that
   kind, bin by bin; a bin the owner cannot fill passes its quota to the nearest one it can. Known
   candidates: same-formula mined decoys and hard isomers. Novel: every generated product of the formula, by
   key. An episode draws each nest evenly from its pool.
   A first version weighted the draws from fixed pools by the pooled bin ratio. A red-team simulation of
   its episodes found it barely moved them: drawn medians 0.20-0.31 against 0.38-0.62 (total variation up
   to 0.59). A weight can only reorder an owner's pool, and 75% of owners had no novel candidate above 0.5.
   It was also at odds with item 7: a proposal corrected for in the loss is undone in expectation.
5. **No hubs.** The generated table holds at most 32 products a structure, all made from it. The novel pool
   is chosen from every product of the formula, so its candidates are mostly relatives' products.

### Objective and head (from the audit)

6. **The score does not grow with spectrum count.**
   - The critic's score is the sum over spectra divided by n^β. β is learned and starts at 0.5.
   - Training draws 1–6 spectra in the validation queries' proportions (36/27/17/16/2/2%).
7. **Sampled-softmax correction.** Each sampled decoy's z is raised by minus its log inclusion probability,
   so a nest's inclusive value estimates the whole nest's. Real lists: the nest counts the draw's repair
   gives, simulated once per owner, and the Poisson approximation within a nest (`nested_inclusion`; the
   repair alone moves a scarce nest's candidates +0.63 nats). Simulated lists: the nest's share drawn of its
   pool. The nest features read z uncorrected, as evaluation gives it. Training only.
8. **The nest's inclusive value is over the whole nest**, not its best 10, so the training and validation
   lists (20 against 150) are normalised alike.

### Systems

9. **Exact factoring of `frag_mlp`'s first layer.** The formula block is composed with `formula_lin` (20
   inputs a slot in place of 256) and the molecule block is applied per molecule and gathered: about 1 TF of
   7 a step. Checked against the concatenation: equal to 2e-6, gradients to 5e-5 relative.
10. **Final evaluation** drops the live full-shortlist streams (`casmi.critic.score` reproduces them offline).
    Gradient statistics every 200 steps.
11. **`activation_memory_budget`** on the critic's compiled trunk. It is the headroom for 6 spectra.

## Runs and decision

- `v9_a`: everything.
- `v9_b`: items 3 and 5–11 on v7's fold and init. This measures what the natural-product episodes add.
- Read on val_v7 against v7:
  - fused pooled over constant: v7 +0.0225 ± 0.008;
  - standalone strict np/pub: v7 0.275 / 0.322;
  - memorisation gap;
  - curve over eval steps.
- Then 8 stage-2 fits and the paired headline against the guided readout bag.

## Later tracks, not in v9

- **A list-level novelty model.** Invest only if a cheap probe reaches AUC 0.85.
- **Transductive label shift and congener links over the test set.** The competition rules on unlabelled test
  use must be checked first.
- **A cross-fitted, low-capacity evidence calibrator** with per-spectrum reliability.
- **A collation rewrite** for the 3–5x loader speedup.

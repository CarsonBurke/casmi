# Brief: recall (the cascade's first stage, trained for recall on served rosters)

Read `docs/briefs/2026-11-20/common.md` (all of it, especially the closing sections: target architecture, loss budget,
judge by similarity, host resources) and `docs/briefs/2026-11-21/state.md` first. Worktree `.worktrees/recall`, branch
`recall`.

## Why this exists
The loss budget (data/tmp/budget_20261121/BUDGET.md) says hidden truths are mostly lost outright, not demoted: the
board's top-1/MRR ratio matches eval's. The largest headroom class is present truths lost past rank 25 (~.06), and
absent truths (~.05) can only score if generated candidates survive to the reader. Today's first stage is W1 stage 1
with a hard top-500 cut. On the exposed inverse, generated-origin truths survive a top-1000 cut at .930 against .986 for
catalogue truths, and the inverse is weakest exactly where truths are far from training (judge's split: far-band RR
.129). The first stage was never trained for what it is used for: recall over the full served roster (catalogue across
formulas, edit products, library-only rows, writes), on unfamiliar chemistry.

## Goal
A first stage whose guarded recall@K on the held panels is near the reader's ceiling at a K the T4 budget can afford,
uniformly across origins (catalogue, generated, library) and similarity bands. Then the cascade's K is chosen from
measured recall against cost, not fixed.

## Starting points (not a prescription)
- Clean guarded inverse: runs/inverse/guarded-w1-whole-source-v2/best.pt (bench). It has separable 512-D towers (A0)
  and a cross head (A1). Bench is reading its all-row truth-formula scores plus a 10% weighted off-formula sample on
  both held panels; that is your baseline recall@K by origin.
- Served roster and provenance: data/roster/v2 (casmi.roster), provenance/{enveda,np,queries}.parquet (edits pending).
- omni-scale's origin-balanced draw (branch omni-scale, 7b7bef3): at serving ~43% of truth-formula negatives in top-2k
  are generated, and whole-pool sampling made origin a label. Use the same lesson.
- The architect's cascade and T4 budget: data/tmp/architect_20261121/ARCHITECTURE.md.

## Questions you own
1. What limits recall now: the objective (trained on top-K lists, not full rosters), the negatives (no generated rows),
   unfamiliar chemistry (training units not held out by series), or capacity?
2. What objective trains a retriever for recall over a roster that is half generated: listwise over full rosters with
   importance-weighted sampling, contrastive with series-held-out units, distillation from the reader stack, or
   something better?
3. Whether the two-tower can carry A0 alone at serving (structure embeddings shipped, a 22M-structure window costs
   ~22.7 GB fp16: is that the right representation, or a product-quantised or smaller one?).

## Constraints
Machine-learning skill rules (no smoke runs; mlq; one seed; price and predict before GPU). Host rules in common.md.
Guarded regime per common.md; state the regime on every read. Bring a design with predictions and price before GPU.

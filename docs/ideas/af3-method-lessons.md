---
idea: af3-method-lessons
title: Method lessons from AlphaFold 3: unify, condition heavily, rank rollouts
status: open
since: 2026-11-11
pitch: one network for generation, scoring and ranking; most compute in the conditioning; a confidence head ranks its own rollouts
topics: architecture, training-recipe
---

# Method lessons from AlphaFold 3: unify, condition heavily, rank rollouts

## Claim

Prompts, not rules (lead, 2026-11-11).

- Unify instead of special-casing: one general framework beat every specialist tool, and removing
  domain-specific parametrisations (frames, torsions, violation losses) cost little once the objective
  delivered them. Here: one network for generation + scoring + ranking, not three tools glued together.
- Most compute in the conditioning, a cheap generator on top, a confidence head trained on the generator's
  own rollouts ranks samples. Here: trunk over spectra (+ references as templates), cheap structure
  generator, confidence ranker over generated AND database rows. Database rows become one proposal source.
- Generative training gives sharp local answers under global uncertainty (sharp substructure even when the
  scaffold is unsure).
- Test-time scaling: top-ranked quality kept improving up to 1,000 seeds for the hardest class only; more
  samples per seed did not help, more diverse conditioning did. Here: diversity of proposals (seeds,
  formula hypotheses, reference subsets), ranked by a calibrated confidence.
- Abilities learn at different rates and some overfit early: per-ability resampling and checkpoint
  selection on a weighted mix of cell metrics. Strict date / homology cutoffs for every evaluation.
- Cross-distillation used surgically to fix one failure (hallucination), not to imitate.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

"""E2S: one evidence-to-structure model (docs/history/e2s-design-2026-11-09.md).

  graphs   molecules as tensors (elements, bond-type matrix, charges, hydrogens) with a metric-key round trip
  flow     discrete flow matching on bond types: the mixture path, its noise levels and the likelihood-ratio score
  model    spectrum trunk, candidate module, bond-flow and confidence heads
  data     batches: one trunk pass per query feeding many (molecule, noise) copies
  train    training on corpus (spectrum, molecule) pairs
  score    scores of a candidate table
  measure  standalone same-formula RR@25 of those scores against the stored references
"""

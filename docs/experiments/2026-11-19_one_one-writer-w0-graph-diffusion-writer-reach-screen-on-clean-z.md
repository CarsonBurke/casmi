---
date: 2026-11-19
line: one
arm: one-writer-w0-graph-diffusion-writer-reach-screen-on-clean-z
status: stopped
result: "w0 reach screen no-go: reach@25 0/65 on clean z (Wilson upper .056) vs A's .112; the screen stopped at its rule"
topics: writer, generation, c3-absent-truth
---
## 2026-11-19: one writer w0, graph diffusion writer, reach screen on clean z (no-go)
- Run: runs/one/writer/w0 (branch `one`; grid12; recipe {"steps": 19000, "decay": 3800}; hold-out novel_z v3
  0dd228c5...f0c6). Train read at 19,000: holdout z NELBO 91.17, still falling (z_np 100.7, z_other 87.5,
  z_series 169.2).
- Screen (pre-registered in data/tmp/aligned_20261116/predictions.md): a random 200 of clean z (688), 512 draws,
  64 rescored at M=4, no null rescoring. Go-on rule: full read only if the Wilson 95% lower bound on reach@25 is
  above A's .112.
- Result at 65 queries, where the rule was decided: reach@25 0/65 and written 0/65 (upper bound .056). A (SMILES
  writer, same hold-out): .112. NO-GO; the screen stopped.
  - 19% of samples valid (bad hydrogen total 30%, RDKit 50%); distinct/valid .999; 114 decoder steps a sample on
    average; 32 GPU-s a query.
- Open: whether the invalid share is the decoder's within-step joint draws (hydrogen totals) or the model. A
  pre-existing truth-rescoring bug (truth graph on the element-sorted layout) voids truth_logq; reach is
  unaffected. Scope: one checkpoint, temperature 1, budget 1, clean z only.


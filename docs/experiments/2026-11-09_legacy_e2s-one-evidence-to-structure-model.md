---
date: 2026-11-09
line: legacy
arm: e2s-one-evidence-to-structure-model
status: legacy
result: pre-registration only: E2S single evidence-to-structure model; stage-1 predicted standalone RR@25 .44 (.36-.52) vs readout .459, fwd_ll .398; stage-2 generator predicted .35 vs grammar .275; read in 2026-11-10_legacy_e2s-t1-scored-result.md
topics: architecture, forward-model, generation
moved_from: ABLATIONS.md line 9800 at b2b89c7b
---
## 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)

User direction: read AlphaFold 3, consider flow matching and large objective/architecture changes; do not
index on what the literature has already shown. Design, sources and risks: `docs/history/e2s-design-2026-11-09.md`.
One model replaces inverse rerank, forward, readout, LightGBM and the edit grammar: a spectrum trunk run once
per query, a cheap permutation-equivariant candidate module run on many (candidate, noise) copies, a discrete
bond flow at all noise levels, a peak-by-atom membership head, and a ranking head trained on stopped states.

- **Stage 1 gate (scorer).** Standalone same-formula RR@25 on the 2,212 truth-present groups (`fwd_ll` .398,
  readout .459). Predicted: confidence logit .44 (.36 to .52); with the conditional-minus-unconditional bond
  likelihood ratio .47 (.38 to .56). P(beats readout on first full training) = .4. P(likelihood ratio adds) = .5.
  Stage 2 with E2S columns added to W1's: np +.01 to +.04, pub +.005 to +.03, e180 C2 +.01 to +.04. Below .40
  after the first training sized by measured throughput (GPU-hours stated before the run; job length follows
  need, with measured loader throughput and exact resume as the admission bar): one defect hunt, then recorded
  as failed.
- **Stage 2 gate (generator).** Temporal benchmark, 1,000 products from the 20 nearest pre-2017 seeds; grammar
  .275. Predicted .35 (.22 to .50); P(above grammar) = .55. np/pub C2 change with products admitted: within
  +/-.01 (the claim most likely to be wrong).
- Selection metric: e180 x C2, PubChem-only and low NP-likeness strata, scaffold-disjoint; np/pub C2 as veto.


---
date: 2026-11-10
line: legacy
arm: e2s-build-started
status: legacy
result: pre-registration only: E2S build streams (scorer, isomer store, seed coupling, membership) with lead predictions; read in the 2026-11-10_legacy_result-e2s-* records
topics: architecture, generation
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9820 at b2b89c7b
---
### E2S build started (2026-11-10; four parallel streams, new files only, nothing measured yet)

- `e2s-build`: `casmi.e2s.{graphs,model,flow,train,score}` and the first falsifier (low-noise bond likelihood
  ratio and confidence logit vs `fwd_ll` .398 / readout .459, standalone same-formula RR@25).
- `e2s-isomers`: formula-indexed memory-mapped store over the 91M database, so ranking lists are real
  same-formula isomers (nearest by fingerprint mixed with uniform) and the unconditional half of the flow
  draws database structures. Lead's prediction before the numbers: at least .8 of corpus training molecules
  have 8 or more database isomers, and nearest-isomer Tanimoto is higher than in `decoys`/`hard`/`mined`.
- `e2s-coupling`: element-preserving atom bijection between same-formula molecules minimising differing bond
  entries (the seed-coupled flow source). Decides stage 2. Lead's prediction: of post-2017 natural products,
  .35 to .55 have a pre-2017 same-formula seed within 6 differing entries; .2 to .4 have no same-formula seed
  and need a formula-changing source.
- `e2s-membership`: (peak, atom) targets from `MolStore` fragments. Lead's prediction: network-free
  membership statistics rank below `fwd_ll` standalone (.25 to .38); the head is worth keeping only if it
  adds to the flow as an auxiliary, which the first statistic cannot show.
- Job-length rule as corrected by the user: length follows need; admission bar is measured loader throughput,
  measured memory and exact resume.


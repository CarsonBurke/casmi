---
date: 2026-11-10
line: legacy
arm: result-e2s-seed-coupling-how-far-truths-are-from-available
status: completed
result: seed coupling: top-20 same-formula rows within 6 entries of truth e180 .797, np .968, pub .917; post-2017 NPs best of 20 seeds within 6 .279, within 12 .503; no same-formula seed .056; generator must work at 8-12 entries
topics: generation, catalogue-prior, shortlist
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 9875 at b2b89c7b
---
### Result: E2S seed coupling, how far truths are from available seeds (2026-11-10, CPU)

Code `src/casmi/e2s/coupling.py`; tables `data/tmp/e2s_20261109/coupling/tables/all.md`; predictions written
first in `data/tmp/e2s_20261109/coupling/PREDICTIONS.md`. `n_diff` = differing bond entries plus differing
node variables (hydrogen count, charge) under the best element-preserving atom bijection found; one moved
substituent costs 4. Solver agrees with exhaustive search on 8,000 of 8,000 small pairs; at 20 ms it is at
the best-known count for .975 of 1,500 eval pairs and is short mostly above 20 entries.

- **Served shortlists are dense with near-isomers of the truth.** Best of the top 20 same-formula rows by
  served score is within 6 of the truth for e180 .797, np .968, pub .917 (median 4 in every cell). Where the
  truth is absent from the shortlist (534 queries): .500 within 4, .599 within 6, .723 within 8 (e180 C3
  .581, pub C3 .695). e180 C3 is a simulated deletion, so this is not a novel-structure number.
- **Temporal benchmark (3,000 post-2017 natural products against the pre-2017 world):** best of 20 nearest
  same-formula seeds within 6: .279; within 12: .503; controls .517 within 6. Targets no one-step grammar edit
  reaches (2,174): .163 within 6, .395 within 12. No same-formula seed at all: .056 (.160 with NP seeds only).
- **Lead's predictions were wrong on both counts.** Predicted .35 to .55 within 6: measured .279. Predicted
  .2 to .4 with no same-formula seed: measured .056. Same-formula seeds almost always exist; they are farther
  than I assumed. Formula-changing sources are not shown to be needed for a material share.
- **Truth-to-mined-rival distribution** (101,821 pairs, held-out keys removed), the trainer's noise schedule:
  n_diff p10/p50/p90 = 8/16/26, bond part 6/12/19; rank-0 rivals median 8 (41 % within 6); grows with size
  (median 8 at 15 atoms or fewer, 26 at 30 to 40). 15.0 % of mined rivals have another formula.
- **Fingerprint similarity predicts n_diff** (Spearman about -.7 over pairs, -.6 to -.66 within a query);
  below Tanimoto .4 almost nothing is within 6. Retrieval can pick seeds.
- **Tautomer canonicalisation buys nothing on these sets** and inflates 7 % of one-move pairs.
- Reading for stage 2: on eval-like absent truths a 6-entry seed-coupled move covers .6; on truly novel
  natural products .28 (.50 at 12 entries), about the grammar's one-edit reach (.275) at 6 and well above it
  at 12. The generator must therefore work at 8 to 12 entries, not 1 to 6, to beat the grammar on reach; how
  many products that takes per query is the open cost.
- Not done: deep seed search (200 seeds, job 19445), cross-formula n_diff, solver ablation.


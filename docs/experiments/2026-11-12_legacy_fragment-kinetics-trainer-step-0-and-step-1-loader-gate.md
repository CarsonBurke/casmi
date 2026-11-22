---
date: 2026-11-12
line: legacy
arm: fragment-kinetics-trainer-step-0-and-step-1-loader-gate
status: legacy
result: zero-training step 0 RR@25 raw .663 vs centred .430 vs pmi .387, so rank on raw u; step-1 loader gate FAILS (12,455 us/row vs target 10,000, only ~1.2x better); source parity chosen to remove the structure cue
topics: forward-model, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10904 at b2b89c7b
---
### Fragment-kinetics trainer: step 0 (PMI at zero training) and step-1 loader gate (2026-11-12, agent e2s-build; `docs/history/fragment-kinetics-trainer-2026-11-12.md`; `data/tmp/e2s_20261109/train_predictions.txt`; jobs 19805, 19809, 19824, 19825)

Step 0, fwd-v2 units, zero training, RR@25 own spectra: raw .663 / ctr_half .508 / ctr .430 / pmi .387;
own-swap raw .595, ctr_half .550, ctr .468, pmi .418 (swap chance ~.04). Banks up to 48 (19805): 4-15 raw .682
vs ctr_half .630; 16+ .842 vs .810. Centring loses at every bank size; about half noise, the rest real signal
removed. Decision (lead): rank on raw u; remove the structure cue at the data level (source parity: truths
reached by the generator presented as generated rows; probe AUC generated-truth vs generated-negative at
chance) plus the swap gate and a separate prior head. Reason: a learned "looks generated" penalty would
remove exactly the non-database truths the generator exists to reach.
Step 1 gate (19825, machine load 60-65): equality old Collator vs new path max |d spec_ll| 1e-5 fp32 (10,334
spectra), fp16 max .045; in-graph matching GPU 666 us/row (fragcost shape), group shape 3,188 us/row (~37 us
per pair), pair-slot fill .69-.71. Loader FAILS: 12,455 us/row one process (target <= 10), only ~1.2x better
than the old Collator: the batch buffer is O(pairs) (2.4 MB/row). Fix: ship per-molecule arrays (~27 KB/row),
expand pairs and items on the device with query-level sharing. Device matcher dropped 288,684 edges on
fragcost (no split as the CPU Collator does): zero overflow becomes a hard invariant.
Tautomers: rows read as drawn (drawn != canonical: truths .074, reach generated .027, reach db .013;
canonicalising costs 5-13 ms/row, 130-330 CPU-h for the store). M2 on fwd-v2: per-query |d| p50 .80 vs
margin 1.95, win flips .26, drawn wins .705 vs canonical .659. HetAtomTautomer hash rejected (invariant on
41-54 % of changed rows).


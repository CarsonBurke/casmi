---
date: 2026-10-07
line: legacy
arm: fwd-v3-fragment-attention-throughput-and-the-evaluation
status: completed
result: fwd-v3 fragment attention dropped: val_ll -1.3725 vs fwd-v2 -1.3730 (tie) at 4.7x step cost (430 vs 91 ms); flex-attention eval failure fixed; frag_mlp factoring +3% speed
topics: forward-model, speed, architecture
moved_from: ABLATIONS.md line 1303 at b2b89c7b
---
### fwd-v3 fragment attention: throughput and the evaluation failure (2026-10-07)

`casmi.forward.fragset` (`model.frag_layers=2`). The first bench gave 830 ms a step, 9x fwd-v2's 92 ms:
flex attention's backward accumulates a captured bias's gradient by one atomic add per score element into
the few (head, relation) entries a tile reads. Copies of the bias table indexed by the low 6 bits of both
the query and key index (4,096 copies) bring it to 408 ms (peak 20 GiB); the flex backward is about 110 ms
of that per layer. The full run (12035) then failed at its step-0 evaluation: Inductor cannot lower the
no-grad flex attention whose score_mod reads the copies (a computed buffer: "convert FlexibleLayout to
FixedLayout first"). Without autograd the bias is now read from its table. Requeued as 12038, gated on the
CUDA fragment-set tests (with a no-grad compiled case).

- **Attempts 2-3 (12038, 12043) failed the same way.** Neither the bias copies nor the value tensor were the cause
  (`v.contiguous()` did nothing). Torch 2.14's flex lowering builds the score_mod and mask_mod subgraphs before it
  realises their captured buffers, so a capture that is an elementwise expression over an unrealised reduction or
  scan inlines that expression, and the template then finds the reduction's buffer with a flexible layout. Two
  captures were such: the atom count (two bit sums added, then cast) and the run index (a cumsum minus one, then
  cast). Training hides it: flex's backward saves the captures, which makes them graph outputs, which Inductor
  realises as they are lowered. Fix: `fragset.runs` starts the cumsum at 0 and `atom_counts` is one int32
  reduction, so every capture is a materialised buffer. A no-grad compile test over an in-graph context fails on
  the old code and passes on the new (9 fragment-set tests). Bench (12057): eval 96 ms a batch against 32 ms
  without the fragment layers, train step about 430 ms against 91 ms. Attempt 4 queued as 12065.
- **Attempt 4 (12065): trained, no gain; dropped.** Autoculled at step 6,216 of 8,910 (no metric improved over 8
  evaluations). Best EMA `val_ll` -1.3725 against fwd-v2's -1.3730 (both at about step 6,300), `val_explained`
  0.6447 against 0.6420: a tie in likelihood at 4.7x the step cost (430 against 91 ms). The guided-chain
  evaluation (`data/tmp/v8/eval_fwd3.sh`) is not run: stage 2 reads the likelihood, which did not move. Which
  fragment of a molecule keeps the charge is not what fwd-v2 is missing, or two layers over relation codes
  cannot learn it.
- **G2 (`frag_mlp` factoring) bench (12037):** step 95.5 / 91.6 ms (old, two benches) against 92.7 / 89.0 ms,
  peak 13.20 against 12.59 GiB. A 3% speed-up; kept, since it is exact.


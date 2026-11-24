---
date: 2026-11-08
line: legacy
arm: retrieval-augmented-forward-model-rag-v1
status: completed
result: rag_v1 retrieval-augmented forward ties fwd-v2: np/pub C2/C3 macro +.008 [-.015,+.030] (n 1149), e180 -.004 [-.015,+.006]; no gain over its no-reference arm; similarity prior +.202 np/pub is a library artefact; not adopted
topics: forward-model, library-matching, analogs
moved_from: ABLATIONS.md line 9026 at b2b89c7b
---
## 2026-11-08: retrieval-augmented forward model rag_v1 (completed, negative: ties fwd-v2)

A MARASON-style forward model: fwd-v2 conditioned on the measured spectra of the target's nearest library
structure (`casmi.forward.reference`, `casmi.forward.rag`, assays `casmi.forward.rag_eval`). Matching is sparse.
Fragment formulas use linear keys, and a hash join on u and u - delta gives the same and shifted channels with no
dense matcher. Atoms are mapped through Weisfeiler-Lehman radius-0..3 environments. The reference side is fully
precomputed: a pool of 1.91M spectra over 263k molecules, 237M annotations, and GPU Tanimoto neighbours.

- **Learned gate.** A learned per-(spectrum, fragment) gate over {same, shift, none} feeds an additive copy term
  into the item head.
- **Initialisation.** New modules are zero-initialised, and the model warm-starts from `runs/forward/v2/best.pt`.
- **Library alias.** Training uses reference dropout 0.15, and enveda-np-examples is aliased to enveda-180.
- **Leakage controls.** The pool is the trainer's own training spectra. Training is leave-self-out by metric key.
  Scoring adds `exclude_listed`: no reference is a candidate of the same list. This came from the leakage red team:
  without it, C1 decoys took the truth's library spectra.
- **Selection.** Selection uses FCP dev rows re-collated with references (`data/tmp/ragfwd_20261108/dev`).
- **Readout.** The readout is FCP outer plus e180 same-formula lists. The headline is the equal-cell macro over
  np/pub C2/C3. It is compared against fwd-v2 by truth-reference-similarity bin, with these controls:
  - no reference;
  - shuffled references at matched similarity;
  - fwd-v2 plus a similarity prior fitted on dev;
  - fwd-v2 with the library alias;
  - the leave-self-out rule.

Measured train step (local GPU, BF16, compiled, CUDA graph):

| Model | ms/step | Peak memory |
|---|---|---|
| fwd-v2 | 88.4 | 13.2 GiB |
| rag | 98.7 (+12%) | 16.0 GiB |

Loader throughput is 3.8 batches/s (fwd-v2) and 4.2 batches/s (rag) at load average ~170, so training is loader-bound
either way.

Estimated GPU-minutes (also in `data/tmp/ragfwd_20261108/plan.json`):

| Item | Estimate |
|---|---|
| Neighbours (corpus, dev, report) | 6 |
| Step benches | 10 |
| rag_v1 fine-tune: 10 epochs, 1 eval per epoch, ≤3 chained 15-min sessions | ≤ 30 |
| Report scoring, 6 arms of ~5 min | 30 |
| Dev scoring for the prior | 2 |
| **Total** | **~78** |

**Result (2026-11-09).** Used about 85 GPU-min: about 68 before the replays (neighbours, benches, 3 training
sessions totalling 45 min, dev scoring) plus 17 for the report replays. Training autoculled at step 2970; the best
EMA dev macro is .2590 at step 1188, against fwd-v2's .2605. Report readout (`data/tmp/ragfwd_20261108/results/`)
gives delta MRR@25 against fwd-v2 with paired 95% CIs. n counts queries with candidates; 12 queries with no rows
are dropped (FCP counts them as 0), and 147 np/pub and 370 e180 queries have no truth in the shortlist (RR 0 in
every arm).

| Readout | n | fwd-v2 | rag | rag, no reference | fwd-v2 + similarity prior |
|---|---|---|---|---|---|
| np/pub C2/C3 macro | 1149 | .221 | +.008 [−.015, +.030] | +.006 [−.014, +.026] | +.202 [+.169, +.236] |
| e180 C2/C3 macro | 998 | .418 | −.004 [−.015, +.006] | +.003 [−.005, +.011] | −.040 [−.058, −.023] |
| e180, truth similarity .4–.6 | 229 | .646 | −.037 [−.090, +.010] | −.012 [−.060, +.029] | −.195 [−.272, −.121] |
| e180, truth similarity .8–1 | 52 | .702 | +.024 [−.070, +.110] | +.035 [−.040, +.112] | +.182 [+.076, +.293] |
| np/pub, truth one-site delta | 780 | .258 | +.012 [−.015, +.038] | +.006 [−.016, +.028] | +.230 [+.195, +.267] |
| np/pub, truth multi-site delta | 222 | .200 | −.008 [−.070, +.052] | +.005 [−.053, +.062] | +.163 [+.086, +.250] |

- **No pathway gain.** Within each similarity bin, pool and cell, rag is within noise of both fwd-v2 and its own
  no-reference arm. Excluding the 34 queries with a pool near-copy (similarity ≥ .95) changes nothing.
  - The shuffled-reference control (only the qid % 4 = 0 shard, 549 queries) is also null.
  - Red team: the pathway is not inert. Rank changes against no-reference are .06 RR per query, with
    content-dependent effects (shuffled references move scores less than real ones). The net effect is zero.
- **The similarity prior is the library-series artefact, not a leak.** No truth or truth metric key or ik14 is
  among its served neighbours. The gain sits in truths whose nearest pool structure is ≥ .7 (+.028 below .7) and
  reverses on e180.
- **Relation breakdown (Gemini critique).** Atom-mapped sites come from `casmi.forward.rag_relations` on truth plus
  4 rivals per query. `exclude_listed` leaves almost no same-formula references (1 truth); truths split into
  1350 one-site and 368 multi-site deltas.
  - A local per-fragment shift channel raises the truth's reach but raises the rivals' more: the share of queries
    where the truth reaches more of the query falls from 81% to 69% (e180) and from 61% to 46% (np/pub). So
    whole-molecule shifts were not what held rag back, and a local-shift retrain is not recommended.
- **Not adopted.**


---
date: 2026-11-09
line: legacy
arm: forward-model-todo-list-glacier-style-fragment-decoding
status: legacy
result: pre-registration only: forward-model todo T1-T4 (released GLACIER/ICEBERG as stage-2 evidence predicted +.005 to +.012; pooling ablation; GLACIER-style decoder +.005-.015; MARASON neural matching 0 to +.01); nothing run
topics: forward-model, architecture
moved_from: ABLATIONS.md line 9622 at b2b89c7b
---
## 2026-11-09: forward-model todo list: GLACIER-style fragment decoding, MARASON-style neural matching, released checkpoints (proposed; nothing run)

Why these are open. Neither published mechanism has had a test that matches its design:

- **Fragment attention.** FCP (October 9–24) added fragment-conditioned queries to the existing 4-head atom pool,
  with no fragment-to-fragment attention; fwd-v3 (`frag_layers=2`) added fragment-set attention with shared
  pooling. The two were never combined (the FCP plan forbade it). FCP's arms were culled early at unequal
  exposure; at matched 2,960 steps the query arm was +.0031 with better likelihood. Its −.0335 is a readout-head
  contrast on 246 queries (raw score −.0042), and np carries it in the all-fold0 breakdown (−.217 on 47 np
  queries, +.036 on 293 pub). fwd-v3 tied on likelihood and was autoculled at step 6,216 of 8,910, yet added
  +.011 [+.003, +.019] route-free in the PoE (+.002 full protocol).
- **Reference matching.** rag_v1 (November 8) matched reference to target fragments by a formula hash join and
  WL atom environments, with a learned 3-way gate, in a 45-minute warm-started fine-tune. MARASON's dense learned
  matcher was not built. In MARASON's Table 3 the fixed matchers take half or less of the neural matcher's cosine gain
  (.739 no RAG, .742–.746 fixed, .753–.757 neural).
- **Released checkpoints.** No MassSpecGym-trained GLACIER or ICEBERG checkpoint has been scored. The October 9
  audit stopped under the data rules of that date; hosts have since approved them (742991, 745841, 748882).

Predictions below are recorded before any run. Deltas are MRR@25 against the matched control unless stated.
Suggested order: T1, T2, T4's gate, T3, T4.

**T1. Released MSG-trained GLACIER and ICEBERG as stage-2 evidence.** Cheapest item, largest predicted gain.
- Question: do their scores add to W1/A3's stack on our frozen lists?
- Treatment / control: score the frozen shortlists with each released MassSpecGym checkpoint; add
  likelihood/cosine features to stage 2 and to the PoE, addition and replacement of `fwd_ll`. Control is the
  unchanged stack under the same folds.
- Preconditions: redo the provenance audit under the current AGENTS.md. ICEBERG 2.1's NIST'23 weights are
  excluded; only MassSpecGym-trained weights qualify. 753662 requires reproducibility of intermediates. Check
  Kaggle runtime. GLACIER's MSG config is [M+H]+ only; ICEBERG's is [M+H]+ and [M+Na]+.
- Prediction: full-protocol headline +.005 to +.012, P(positive 90 % lower bound) about .5; larger on pub than
  np or e180; near zero on negative mode (no coverage). Public notebooks report +.006 to +.013 LB from these.
- Also serves T3: if a full GLACIER adds nothing to our stack, T3's ceiling is low.

**T2. Pooling ablated downward (diagnostic, not a predicted gain).**
- Question: is fragment pooling a binding limit at all?
- Treatment / control: fwd-v2 recipe with (a) the attention-pool block removed (means, cuts, formula, global
  only), (b) the inside/complement mean blocks removed. Control is a fresh matched fwd-v2. Fixed step count in
  every arm, no ranking-plateau cull.
- Prediction: (a) loses under .005 on the np/pub C2/C3 macro and under .005 nats of `val_ll`. If so, richer
  pooling alone is the wrong lever and T3 rests on fragment-to-fragment interaction and the objective.

**T3. GLACIER-style fragment decoder, combined.**
- Hypothesis: fragment states that attend to their own atoms and to other fragments, over several layers, order
  shared-ion intensities between isomers better than one conditional pool or two set layers alone.
- Treatment: 2–4 decoder layers, each a fragment-to-member-atom attention (`pooling.fragment_attention`)
  followed by a `FragmentSetBlock`. Arms: both; queries only; set only; capacity-matched constant-query (PMA)
  control; fresh `fcp_ctl`. A second factor, after the first readout: same-formula contrastive fine-tune
  (GLACIER's last stage) on the best arm and on the control.
- Protocol changes from FCP: equal fixed exposure with a matched-step readout; decide on the raw forward score
  over reserved same-formula lists and on PoE addition, not on a readout head; report np and pub separately.
- Cost: set layers were 4.7× a step and fast_v3 failed the 1.5× gate. Either amend the budget before training
  or bound set attention (same-formula and nested relations, or top-K fragments by a first-pass logit).
- Prediction: standalone macro +.005 to +.015 over the control, P(≥ +.01) about .3; PoE addition route-free at
  least fwd-v3's +.011, full protocol 0 to +.005. Likelihood improves more reliably than ranking. `joint_rank`
  already gave a listwise forward head +.001, so the contrastive factor is predicted small on its own.

**T4. MARASON-style neural fragment matching in the retrieval-augmented forward model.**
- Gate first (CPU, saved rag_v1 tables): on reserved lists, how often do the truth and its top-5 rivals retrieve
  the same reference structure? If most do, any matcher has to separate candidates by alignment differences
  alone; record the share and the rag − no-reference delta by shared versus distinct reference before building.
- Treatment: a separate matching encoder over fragment states (inside, complement, cut count, formula, neutral
  loss) with nesting/DAG propagation; cosine similarities and a softmax over the reference's annotated
  fragments; the item head receives the matched reference embedding, matched intensities, match score and
  reference Tanimoto; no-reference fallback at Tanimoto ≤ .2. Full training schedule, not a 45-minute fine-tune.
  Second factor: train with same-formula rivals that share the reference in the loss, so the matcher is
  rewarded for discriminating, not only for likelihood.
- Controls: rag_v1's sparse matcher at equal exposure, no reference, shuffled reference at matched similarity.
  Keep `exclude_listed` and leave-self-out.
- Prediction: positive where the truth's reference similarity is ≥ .5 (e180 bins +.01 to +.03); np/pub macro 0
  to +.01, P(95 % interval excludes zero) about .2. Main risk, from rag_v1's shift-channel analysis: softer
  matching raises rivals' reach more than the truth's. The shared-reference loss is the part I expect to matter.


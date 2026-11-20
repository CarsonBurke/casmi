# macro-1: where the program sits in a local minimum (critic, 2026-11-20)

Written for the lead. The user's framing: the goal is the model closest to 100% on the private board over the long
run, not the next board delta. This note is about approach, objective and architecture first; allocation comes last.
Nothing here was run. Numbers are quoted from the files named. Where a number came from an agent transcript and not
a file, it is marked (transcript).

## 1. The thesis: we have one problem and keep solving slices of it

To reach 100%, every hidden query needs its truth in the candidate set and ranked first. The program splits that
into "catalogue ranking" (W1, judge, omni2, omni-full, omni-scale, pairwise, dc2) and "absent truths" (writer, gate,
inserts). Each line builds its own rosters, negatives and objective. The record says the split is artificial, and
that one shared defect sits under most of the nulls:

- **Proposal is mostly solved in distribution; placement is not.** On bench v3 C3, c2's own 512 writes contain the
  truth for e180 .894, np .784, pub .662; @25 it is .849 / .773 / .614
  (`data/tmp/writer_20261120/reach_v3/summary.json`). Caveat: e180 C3 is a simulated deletion of PubChem vendor
  compounds (ABLATIONS 2026-11-09), and pub/np "C3" are deletions too, so true-novelty reach is lower. Still, the
  truth is usually *in the union of catalogue and writes*. The question is which candidate goes first.
- **Every scorer is trained on lists unlike the lists it serves.** dc2: on its training lists, raw RR is .93; on the
  bench truth formula it is .47 (median 567 candidates, including c2's writes). The raw-CE arm had "almost no
  gradient beyond MLE" because the training lists were already solved (ABLATIONS dc2, arm raw). Judge trains on 48
  rows per member against serving pools with a median of about 5,400 (`ideation_20261120/synthesis.md` §3A). The insert
  verifier ranks generated structures above correct catalogue truths: -.085 over 2,750 queries, judge proxy -.156
  (lead.md, insert placement). The listwise c2 continuation was solvable without spectra. "Hard negatives" were closed
  only for frozen-latent heads whose rows were separable on structure.
- **Prior and evidence are entangled in every learned score.** c2's per-structure offset is untouched by listwise CE
  (zero gradient along it, dc2 diagnosis). On bench v3 that offset is signal because of panel selection. On the
  Enveda series, catalogue popularity alone scores .0057; on NP it scores .416 (dc2 scope note). Board transfer for
  near-incumbent changes is k = .23 ± .16, and per source it is pub -.11, np -.14, e180 .11 (kaggle ABLATIONS). That
  instability is what you expect if offline panels reward a prior whose correct weight on the hidden set differs.

The consequence: improving any one scorer on its own lists, then fusing it into a 141-feature LightGBM tuned on
selection-biased panels, will keep landing at ±.005. That is the local minimum. It is not a lack of model capacity.

## 2. What the long-horizon system should be

One decision object shared by every line: **the served union roster.** It holds the catalogue same-formula pool
(uncut), c2's writes and edit products, built for training bags exactly as for test bags, with every generator
cross-fitted so that training writes are out-of-fold.

Scored by **one independent evidence model.** It must be forward or physics-shaped (judge or omni lineage), so it
has no self-preference for c2's writes. Its score is explicitly factored as relative evidence plus a separate small
prior head, the prior including P(absent from catalogue). It is trained listwise on those rosters, with self-mined
negatives refreshed every round (ANCE/MMI-style), plus dense truth-only auxiliaries (an intensity-order head) so
that the parameters which carry near-isomer signal get gradient.

The prior weight and the absent mass are the only parameters offline panels cannot identify. Set them from the
hidden distribution: board subset probes, as the NP-head probe does now.

That one system covers C2 and C3. It replaces the stage-1 cut, the inserts at a fixed bias, and the frozen q at
weight 2. It is the AF3 lesson applied correctly. The issue is not one trunk with many heads. It is making the
training distribution and the gradient paths match the served decision, so that the shortcut does not pay.
Ideation §5.4 says the same: end-to-end finds shortcuts faster than a stack does, unless the lists cannot be solved
blind.

## 3. Assumptions that are likely wrong

1. **"Absent truths are a smaller lever than present-truth ranking"** (common.md). The host defines the hidden C3
   class as "not in PubChem", and public notebooks put its share near .39 (underived; ABLATIONS 2026-11-09). The
   whole board tops out near .54. Anatomy's "present truths carry 86-94% of .510's credit" is a *credit* share; it
   shows where we score today, not where the remaining headroom is. If a ≈ .3-.4, catalogue ranking caps the score
   near .6-.7, and 100% requires generation as a first-class candidate source.
2. **"Closed" ideas.** common.md admits every closure was judged on internal eval that rewards memorisation. Ideas
   whose only value is transfer (GeMS/DreaMS pretraining, membership-free rankers, physics priors, hard negatives in
   a non-frozen model) read null on such panels by construction. Re-open them only on the clean retrain plus the held
   series panels, and only inside the system in section 2.
3. **"Leaky checkpoints are acceptable if conservative."** Clean kin2 on the Enveda block scores .782; leaky stage 2
   scores .967 (omni2, transcript). On 128 Enveda queries, bench's leaky pipeline scores .961 (transcript). A .14-.18
   memorisation gap is larger than any effect being measured. Every head trained on frozen leaky features or q
   inherits it. Until the clean retrain lands, no architecture comparison is interpretable.
4. **"The spectra contain enough for .9."** That was measured on rosters of 2-35 rivals; real rosters have 300-1,400.
   The ceiling on real rosters is unmeasured, which is why a prior, set on the hidden distribution, belongs in the
   optimum (ideation §5.3).
5. **The writer's 89% reach** is being used to say "placement, not proposal". In distribution, yes. For true novelty
   it is unmeasured, and the "settle c2 memorisation first" instruction appears not to have reached the writer agent
   (transcript).

## 4. Moves, in order

1. **Make the clean retrain the critical path.** bench has been queued behind the agent cap since 11:30
   (transcript), and its clean inverse job 22353 sits at mlq priority 0, behind gpufast profiling at priority 3-4.
   Raise it to the top. Every scorer line trains on bench's clean split and reads on the held series panels; nothing
   else counts as evidence.
2. **Start a roster agent** (or re-scope bench's training rosters). Its job: union rosters for training and panel
   bags, with cross-fitted c2 writes (two c2 folds on the clean split; price it first) and self-mined negatives. This
   is the missing shared object; dc2 and the synthesis both point to it.
3. **Collapse the scorer zoo.** omni2, omni-full, omni-scale, judge, pairwise and dc2 are six takes on score(S, G)
   over different lists. Stop omni-scale: scaling a model that does not yet beat stage 2 (omni + c2 .817 vs .838)
   breaks "don't cover weak ideas with compute". Fold omni-full into omni2. After judge's base read and omni2's clean
   checkpoint, choose one trunk by standalone RR on the held panels on identical union rosters, and point the freed
   budget at roster-trained iterations of the winner. Record dc2's lesson (negatives from c2 writes) as a requirement,
   not as another c2 continuation.
4. **Use the board to identify the hidden distribution, not to test deltas.** After the NP-head probe, run probes for
   the absent share (answer only queries whose head is a write, or only those with no catalogue candidate above a
   margin) and for the prior weight. Each is a .04-SD read of a parameter no panel can give.
5. **Lead process.** The lead mostly relays (75 bash calls since entry 200, mostly `cagents send`; transcript).
   Let agents talk directly on shared interfaces (roster format, panels), and have the lead decide only on budget
   and direction. The GPU runs one lease at a time even though common.md now allows sharing. 29% of today's
   lease-minutes went to failed or cancelled attempts (transcript, about 74 of 259).

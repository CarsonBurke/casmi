---
date: 2026-11-22
line: inverse2
arm: s1-c-donor-centred-cross-objective-pre-registration
status: planned
result: pending (drafted, red-teamed and redesigned; held until the settling read, data/tmp/inverse2_20261121/settle/, registers its predictions)
topics: inverse, training-recipe, shortcut-leakage, catalogue-prior
parent: 2026-11-22: inverse2, S1-B the bag model (docs/experiments/2026-11-22_inverse2_s1-b-bag-model-pre-registration.md)
---
### S1-C, the cross head's structure-only term trained out: draft, held for the settling read

**Question** (the lead, after the omni-vs-inverse one-pager). The inverse's score carries a spectrum-invariant term,
f(c). Omni's does not. Omni's matching loss is donor-centred (`src/casmi/omni/objective.py`, C1); the inverse's
cross-entropy has no such guard. Does training f(c) out of the cross head raise the query-specific evidence the head
adds where it serves?

**Evidence for the lever** (data/tmp/inverse2_20261121/onepager/draft.md, np500 db pool):
- **The inverse's scores barely depend on the spectrum.** Within a query, its right and permuted scores correlate
  (Spearman) .70; omni's .13. The permuted score tracks NP_Score at .30 (omni .05).
- **A free cue in the cross CE.** 66% of the cross head's 15 same-formula decoys are catalogue rows never measured, so
  "this looks like a measured molecule" costs the current loss nothing.
- **What f(c) is worth in the gate's fusion** (fuse_prior.json, gains over kin2 + NP_Score):
  - S1-P xe raw +.356, its contrast part +.313;
  - S1-P joint raw +.314, its contrast part +.274.
  - So once a prior is in the fusion, S1-P's f(c) is worth about +.04. (f844's xe f(c) alone costs -.22, but S1-P's
    costs only -.004 to -.047.)

**What the red-team changed** (the first draft's k = 2 donor-centred design, review in this session):
- **Blocking 1: that design was predicted to lose gate 1.** Removing f(c) with g unchanged predicts about -.04 on the
  primary, about 3 paired se. An arm passes only if its query-specific part g gains about .07 or more.
- **Blocking 2: centred k = 2 training mostly trains a 2 x 2 sibling-assignment task.**
  - Each member's sibling column is trivially low, and catalogue decoys enter only as a difference of two spectra's
    opinions.
  - dc2 (2026-11-20) found the same: the centred listwise CE has zero gradient along a per-structure offset, and the
    centred gain shows only under a donor reference.
  - Omni escapes this because its ll is anchored by the NLL. The inverse's cross head has no such anchor.
- **Should-fix:**
  - The cancellation is not exact for this head: a structure cue enters as w(i, c) f(c) through LN and
    cross-attention.
  - The k = 2 pin is mis-specified.
  - Shared lists change the retrieval head's in-batch negatives, and drop singletons, 9.6% of structures, from the
    cross loss.
  - Decoys of member 1 can duplicate member 2's truth.
  - The matched control is a separate arm.
- **Redesign.** The design below avoids every one of these. The centred k = 2 design is kept only as a fallback (B).

**Design (A): product-of-experts debiasing.** S1-P's recipe and full schedule are unchanged: physics conditioning, no
domain or library token, 7 epochs, the same seed, splits, sampler, decoys, LR shape and selection.
- **The bias head.** A small head b(c) = MLP(stop-gradient(mol_c)) reads only the candidate's retrieval embedding
  (out["mol"] at the slot): two layers of width 256 and a scalar output, zero-initialised at the output. It has no
  spectrum input, so it can represent only a structure-only term.
- **Training.** The cross CE is taken over x(i, c) = g(i, c) + b(c), where g is the existing cross logit. It is S1-P's
  CE otherwise: same slots, same target, same masking. Because b fits the structure-only part of the target, g's
  gradient toward f(c) shrinks to whatever b cannot represent.
- **What reaches b.** The stop-gradient keeps b from shaping the molecule tower toward f(c) features. b reads what the
  retrieval loss already put there.
- **Serving.** g alone is the cross column (xe_mean), and joint_mean = inv + g as today. b(c) is written as its own
  column (xb_mean), so stage 2 can weigh the prior, which it already holds in other forms, separately.
- **Retrieval head and loss:** unchanged, and the sampler is unchanged. So S1-P full is the exact control, and no
  matched-sampler arm is needed.
- **Logged diagnostics:**
  - b's spread over a list (std of b across the 16 slots);
  - the CE on g alone against the CE on g + b (detached);
  - the Spearman between g and b over slots.
  - A g that learns -b (compensation) would show as that correlation going strongly negative.
- **Validation and selection.** The model's eval forward returns g, so validation and selection read what serving
  reads. The cull reads the training CE on g + b.
- **The limit, stated.** PoE removes the additive part of f(c). The spectrum-modulated part, w(i, c) f(c), stays in g.
  The read below measures how much remains: the within-query right/permuted Spearman, and the permuted score's
  correlation with NP_Score, per condition stratum (CE band, adduct, instrument), not only pooled.

**Fallback (B), not run unless A fails for a reason B fixes:** centred k = 2 units with a raw CE at weight .25 beside
the centred one, the column-centred pin, both members' hashes excluded from decoys, and the shared-list raw-CE arm as
its matched control.

**Reads.**
- **Gate 1** (scripts/inverse2/s1b/gate1.py, np500). The pairs list gets s1-c against s1-p before any read (the
  red-team's note: it is hardcoded today).
  - Primary: the fused softmax nats of z(kin2) + z(NP_Score) + z(xe_mean), paired against S1-P full. xe is the
    primary, so a change in the inv/xe mix of joint cannot carry the read.
  - Secondary:
    - the same fusion with joint_mean, and with xe_mean + xb_mean;
    - inv_mean fusion, as the attribution check: it should not move;
    - the contrast reads;
    - raw spectrum information;
    - the stratified f(c) diagnostics above.
  - Reference, from the settling read: S1-P's cross head with serve-time centring on 8 reference bags. If S1-C cannot
    beat serve-time centring, the training change adds nothing a serving correction doesn't.
  - Stratified by the np500 truth's training formula-group size.
- **Gate 2** (the final bar): the stage-2 swap, `lab.py variant mk-s1c --replace` then e-m1:mk-s1c @300, against
  e-m1:mk and e-m1:mk-s1p, under the lead's bar (boardw at or above +.010, e180/C2 at or above -.010, no unit below
  -.015). It is also read under e-m1-noprov. dc2 found the offset "signal, not nuisance" on bench v3, so an e180/C2
  drop is an expected outcome of the mechanism working; serving xb_mean to stage 2 is meant to recover it.
- **Standalone** np113 and e517 RR: a diagnostic only.

**Predictions.** Registered after the settling read and before any training step. The settling read decides whether
f(c) is additive, which is what A assumes, and the size of g's deficit under a lower-noise estimate. The registration
must state the size g has to gain to pass gate 1 (about +.07 on xe fusion against S1-P's +.356 if f(c) is worth
about .04 there), and P(pass) against that.

**Cost.** Training as S1-P: about 24 min of GPU at full length. The head is about 70k parameters. It is CPU-tested
(b ignores the spectrum; g + b reproduces S1-P's CE exactly at init, since b's output is zero-initialised) before any
GPU step.

---
date: 2026-11-22
line: inverse2
arm: s1-c-donor-centred-cross-objective-pre-registration
status: planned
result: pending (drafted; held until the settling read, data/tmp/inverse2_20261121/settle/, registers its predictions)
topics: inverse, training-recipe, shortcut-leakage, catalogue-prior
parent: 2026-11-22: inverse2, S1-B the bag model (docs/experiments/2026-11-22_inverse2_s1-b-bag-model-pre-registration.md)
---
### S1-C, the cross head trained on donor-centred scores: draft, held for the settling read

**Question** (the lead, after the omni-vs-inverse one-pager). The inverse's score carries a spectrum-invariant term,
f(c). Omni's does not. Its matching loss is donor-centred over same-formula units (`src/casmi/omni/objective.py`,
C1), and the inverse's cross-entropy has no centring. Does training the inverse's cross head the same way remove f(c)
and raise the query-specific spectral evidence it adds where it serves?

**Evidence for the lever** (data/tmp/inverse2_20261121/onepager/draft.md, np500 db pool):
- Within a query, the inverse's right and permuted scores correlate (Spearman) .70; omni's .13.
- The permuted score tracks NP_Score at .30 (omni .05).
- The cross head's contrast read (right minus permuted, which cancels f(c)) is near omni's.
- Over omni kin2 plus NP_Score, its contrast part adds +.31 ± .03 softmax nats, and f(c) alone costs -.22 ± .05.
- 66% of the cross head's 15 same-formula decoys are catalogue rows never measured. So "this looks like a measured
  molecule" is a free cue for the current loss, which is the shortcut that omni's C1 docstring is built against.
- S1-P has no domain or library token and still carries the larger f(c), so this is not the token.

**Precedents.**
- Omni (C1): donor centring with a gauge pin. m1 (omni-scale record 2026-11-21) found that training does not grow
  f(c) under it: truth AUC on e180 fell from .490 to .442.
- dc2 (2026-11-20): a donor-centred listwise continuation of the writer's c2 over shared 16-slot formula lists. It was
  not the lever on bench v3, but that was a different model, and every panel truth was in its training pack.
- docs/crosshead-design-2026-11-21.md: omni's crosshead keeps donor-centred matching and adds the gauge pin
  (gauge_share .01).

**Design.** S1-P's recipe and full schedule (physics conditioning, no domain or library token, 7 epochs, the same
seed, splits, LR shape and selection). Only the cross term's training changes; the retrieval head and its loss are
unchanged.

- **Units.** A step's 256 molecules are drawn as 128 units of k = 2 measured same-formula training structures. 90.4%
  of training structures with spectra have at least one measured same-formula sibling (85.9% weighted by spectra;
  median formula group 25 structures). The remaining structures are drawn as singletons, and the unit share is
  reported.
- **Shared list.** Each unit shares one 16-slot candidate list: the two truths, then 14 same-formula decoys drawn by
  S1-P's decoy rule for the unit's first member. Each member's spectrum is cross-scored against the whole list. That
  is the same 256 x 16 cross pairs as S1-P, so compute and VRAM are unchanged.
- **Candidate-direction loss** (omni's, for k = 2). Per member i, a softmax over the list of the donor-centred score
  x~(i, c) = x(i, c) - x(j, c), where j is the unit's other member. The target is i's own truth.
  - Any per-candidate term cancels exactly, f(c) included, and the centring terms keep their gradient.
  - Singletons carry no cross term, as omni's k = 1 units carry none. Their retrieval term is unchanged.
- **Gauge pin** (omni's `gauge`).
  - The cross head's member-mean m(c) = mean over the unit's members of x(i, c) is exactly what the centring cancels,
    so the matching gradient never moves it. Serving reads raw scores, so the pin holds it at 0.
  - The loss is the mean of m(c)^2 over the list's columns. Its weight is sized at the first step to gauge_share
    .01 of that step's cross loss per nat^2, then fixed, by omni's rule.
- **Serving.** Raw x(i, c) at serving, as omni. No donors exist for a test query, and none are needed.
- **Logged diagnostics.**
  - raw_ce and raw_top1 (the raw-score CE over the same terms, detached): a raw top-1 well above the centred top-1 is
    the f(c) signature.
  - gauge and gauge_spread (the variance of m(c) over the columns: the part of the gauge that would reorder a raw
    ranking).
- **What the arm bundles.** The unit's second truth is a measured same-formula negative in every cross softmax, where
  S1-P's lists hold mostly never-measured catalogue rows. That removes the shortcut a second way, through the
  negatives' composition. The arm does not separate the two mechanisms, and neither does omni's. If S1-C reads well,
  a measured-negatives-only arm (shared lists, raw CE) is the one ablation that splits them.
- **Not in the arm:**
  - omni's query direction (which member's spectra a structure explains best);
  - any change to the retrieval head (the one-pager retires its within-formula role);
  - bags.
- **Infrastructure.** It runs on molecules_on_host (branch mol-on-host, bit-identical batches) at --vram 16 or below if
  that fits, otherwise at 23.

**Reads.**
- **Gate 1** (S1-B's amended read, scripts/inverse2/s1b/gate1.py, np500):
  - Primary: the fused softmax nats of z(kin2) + z(NP_Score) + z(joint_mean), paired against S1-P full. It passes on
    a 95% interval above 0.
  - Secondary: the same fusion with xe_mean; the xe and joint contrast reads; raw spectrum information.
  - Raw spectrum information is predicted to rise sharply as f(c) goes, so it shows that the objective acted, not
    that the arm is better.
  - Also read: the within-query Spearman between right and permuted scores, and the permuted score's correlation
    with NP_Score, against S1-P's .70 and .30.
- **Gate 2** (the final bar): the stage-2 swap, `lab.py variant mk-s1c --replace` then e-m1:mk-s1c @300, against
  e-m1:mk and e-m1:mk-s1p, under the lead's bar. That bar is boardw at or above +.010, e180/C2 at or above -.010, and
  no unit below -.015. It is read under e-m1-noprov too.
- **Standalone** np113 and e517 RR is a diagnostic only. A drop there is expected if f(c) was earning RR on dev
  panels where the prior is strong.

**Predictions.** Registered after the settling read and before any training step. The read decides whether f(c) is
additive, which is what the centring assumes, and how large f(c) is under a lower-noise estimate.

**Cost.** Training as S1-P: about 24 min of GPU at full length. The sampler (formula-sibling units) and the loss are
CPU-tested before any GPU step.

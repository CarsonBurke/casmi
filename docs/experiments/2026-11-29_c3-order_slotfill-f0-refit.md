---
date: 2026-11-29
line: c3-order
arm: slotfill-f0-refit
status: completed
result: "Exact slot-fill replay (parity 2,749/2,749). Family-held F0 rescale (k=1.5 every fold): nominal board +.0021 [+.0007,+.0035], C3 +.0041 [+.0011,+.0073], C2 +.0011, C1 0. Full refit +.0016 [+.0001,+.0032]. Far below the .030 bin: F0 prefers truth on 61% of pairs but by a median of only .03."
topics: c3-absent-truth, shortlist
---

## 2026-11-29: slotfill-f0-refit (c3-order)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

**Question.** Within the hypothesis channel, slot fill's deployed weights let c2 and A′ outvote F0. On the 131
C3 hypothesis-order losses, F0 prefers the truth 61% of the time and c2/A′ prefer the leader 73%
([mechanism](2026-11-29_c3-order_truth-vs-leader-mechanism.md)). Does a family-held refit of the
within-hypothesis weights recover that credit when read exactly on the seven W1 v2 lanes, and what does it cost
heads that are already right?

**Treatment.** Replay every query's slot fill from `slot_fill.parquet`: features from `casmi.absent.slotfill.features`,
hypotheses refilled into the release's hypothesis slots (`refill`), final order distinct by key, top 25.
1. Arm A, the full refit: a conditional logit over each query's hypotheses (truth = target) on the 15 deployed
   features, with L2 shrinkage toward the deployed coefficients. 5-fold GroupKFold by family.
2. Arm B, mask-robust: scale only the F0 terms (f0_gap, f0_rank) by a single factor k, with c2/A′ frozen. Fit k
   on the training folds.

Control: the same replay with the deployed weights. It must reproduce the archived truth ranks.

**Predictions.**
- The deployed-weight replay reproduces the issued truth rank on ≥ 98% of owners when deduplicating by ik14 (P=.7).
- Arm B picks k between 2 and 6 (P=.6).
- C3 issued delta: B +.010 to +.025, A +.015 to +.035.
- Damage to C1/C2 is near zero, |Δ| < .002 each, because their truths are members, which hypothesis reordering
  never moves (P=.8).
- Net nominal board: B +.004 to +.010, with a family-bootstrap CI excluding zero (P=.55).
- Arm A raises c2 or A′ weight somewhere (P=.5); if so, it is the less mask-robust arm.

CPU only: about 1.4M slot-fill rows, under 2 CPU-min and under 3 GiB.

## 2026-11-29 · Result

Code: `data/tmp/c3_order_20261129/replay.py` (frame and replay) and `refit.py`; numbers in `refit_eval.json`.

**Replay parity.** The deployed weights reproduce the archived issued truth rank on every owner: C1 176/176,
C2 1,427/1,427 (one query has no slot-fill rows) and C3 1,146/1,146. Deduplicating by ik14 suffices on these lists.
A reweighting can lift a hypothesis from below rank 25 into a hypothesis slot. The replay sees that, except for
written truths absent from both the issued list and the Stage-2 labels. The frame has a truth row for 996 of the
1,146 C3 owners.

The fold assignment is a random permutation of families into five folds. In each fold, λ is chosen by inner
family folds on NLL (.01 in all five), and k by board-weighted training MRR over {1, 1.5, 2, 3, 4, 6, 8}.

| Arm | Nominal board | C1 | C2 | C3 | C3 helped/hurt | Heads lost (C3) |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| B: F0 terms × k (k=1.5 in every fold) | **+.0021 [+.0007, +.0035]** | 0 | +.0011 [+.0001, +.0025] | +.0041 [+.0011, +.0073] | 56/41 | 2 |
| A: full refit, L2 to deployed | +.0016 [+.0001, +.0032] | 0 | +.0004 | +.0037 [−.0000, +.0079] | 65/42 | 5 |

The arms differ in direction. Arm A cuts the c2 q_gap weight to .85–.94× and a_rank to .74–.81×. It raises
pmi_gap (spectral PMI of c2) to 1.4–1.7×, sampled_gap to 1.4–1.6×, f0_rank to 1.4× and generated to 1.2×.

**Read against predictions.**
- Parity held.
- k sits below the predicted 2–6.
- C3 gains miss the +.010–.025 range by a factor of three.
- C1/C2 damage is nil as predicted. No C1/C2 truth is a member that hypothesis reordering could move, and C2 even gains.
- B's CI excludes zero, but the effect is a fifth of the bin.

The mechanism record's "F0 prefers the truth 61%" was over-read. The F0 gap on those pairs has a median of
−.031, so F0 is close to a coin flip there. The leader's `m` margin has a median of +1.36. No reweighting of the
existing within-hypothesis evidence separates these same-formula pairs. The .030 hypothesis-order bin needs a
stronger within-formula discriminator, not a new blend of these readers.

Arm B is mask-robust by construction and positive on every class. Its gain is small: +.002 nominal, before the
held-base caveat ([mechanism record](2026-11-29_c3-order_truth-vs-leader-mechanism.md), held-base section).

## 2026-11-29 · Sketch (not built): absence-posterior interleave

Replace the release's fixed channel layout and the promotion gate with one decision per query. Each channel keeps
its own ordered list: members by the fused ranking, hypotheses by slot-fill `m`. Each list gets calibrated
within-channel probabilities: p_i^M for "member i is the truth, given the truth is a member", and p_j^H likewise
for hypotheses. Each query gets an absence posterior π = P(truth ∉ catalogue | spectrum, both lists).

Issue the 25 slots in descending order of the merged scores (1−π)·p_i^M and π·p_j^H. Sorting by these exact
marginals is MRR-optimal for a fixed candidate set. The promotion gate is the one-swap special case, and the
release is the case π ≈ constant.

π should read spectrum-to-candidate evidence that does not depend on catalogue-trained writers:
- F0 and Omni best-member versus best-hypothesis gaps;
- analog/library match strength (C1 marker);
- the member-list spectral margin.

The catalogue fields of the top member go in only as a prior with its own coefficient, so the posterior can be
recalibrated when C3 truths are genuinely absent. Fit π by family on W1 with C3/C2/C1 board weights. Calibrate
p^M and p^H on the held-base lists. Read through the exact replay above, extended to member slots, since the
interleave also moves members. Ceiling on W1: the .030 channel-blocked bin plus the blocked part of the .025
"both" bin. Its masking risk is in π, and it is checkable on the 23 PubChem-absent owners and ideate-chem's read.

## 2026-11-29 · Writer-score contrast from ideate-chem

ideate-chem's contrast (`data/tmp/c3_membership_counterfactual_20261129/writer-score-contrast.json`) covers
rank-2–25 stock-writer truths against their first higher-issued same-formula rival. Median truth-minus-rival
margins, genuinely absent (n=10) against masked PubChem-present (n=203):

| Score | Genuinely absent | Masked |
| --- | ---: | ---: |
| c2 q | −1.70 | +.44 |
| c2 prior | −.277 | −.375 |
| c2 PMI | −.74 | +.75 |
| A′ | −.34 | +.35 |
| F0 per view | +.052 | +.034 |

On writer-only rivals, F0 favours the truth in 8/8 genuinely absent owners against 63/102 masked. So c2 q, c2 PMI
and probably A′ favour masked PubChem truths over genuinely absent ones. F0 does not.

For the arms here:
- Arm B (F0 × 1.5, c2/A′ frozen) moves in the mask-robust direction.
- Arm A's raised pmi_gap weight (1.4–1.7×) moves the wrong way for genuine absence, even though it cut q_gap and
  a_rank. That disqualifies arm A for the board.
- W1 masked truths fit k=1.5, but genuine absence would likely prefer a larger F0 weight and smaller c2 q/PMI weights.
  Ten owners cannot fit that, so leave k at 1.5 until a genuine-absence panel exists.
